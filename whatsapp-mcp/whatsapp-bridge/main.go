package main

import (
	"context"
	"crypto/hmac"
	"crypto/sha256"
	"database/sql"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"math/rand"
	"mime"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"reflect"
	"strings"
	"syscall"
	"time"

	_ "github.com/mattn/go-sqlite3"
	"github.com/mdp/qrterminal"

	"bytes"

	"go.mau.fi/whatsmeow"
	waProto "go.mau.fi/whatsmeow/binary/proto"
	"go.mau.fi/whatsmeow/proto/waE2E"
	"go.mau.fi/whatsmeow/store/sqlstore"
	"go.mau.fi/whatsmeow/types"
	"go.mau.fi/whatsmeow/types/events"
	"go.mau.fi/whatsmeow/util/cbcutil"
	"go.mau.fi/whatsmeow/util/hkdfutil"
	waLog "go.mau.fi/whatsmeow/util/log"
	"google.golang.org/protobuf/proto"
)

// Message represents a chat message for our client
type Message struct {
	Time      time.Time
	Sender    string
	Content   string
	IsFromMe  bool
	MediaType string
	Filename  string
}

// Database handler for storing message history
type MessageStore struct {
	db *sql.DB
}

// Initialize message store
// getMessagesDBPath returns the shared messages database path. The default is
// relative to this binary's working directory (whatsapp-mcp/whatsapp-bridge),
// so MESSAGES_DB_PATH is what keeps the bridge and the Python side pointed at
// the same file when either is launched from somewhere else.
func getMessagesDBPath() string {
	if path := os.Getenv("MESSAGES_DB_PATH"); path != "" {
		return strings.Trim(path, `"'`)
	}
	return filepath.Join(getStoreDir(), "messages.db")
}

// getStoreDir returns the shared store directory (databases and chat media).
// Defaults relative to this binary's working directory
// (whatsapp-mcp/whatsapp-bridge), matching agent/config.py's STORE_DIR.
func getStoreDir() string {
	if dir := os.Getenv("STORE_DIR"); dir != "" {
		return strings.Trim(dir, `"'`)
	}
	return "../../store"
}

func NewMessageStore() (*MessageStore, error) {
	dbPath := getMessagesDBPath()

	// Create directory for database if it doesn't exist
	if err := os.MkdirAll(filepath.Dir(dbPath), 0755); err != nil {
		return nil, fmt.Errorf("failed to create store directory: %v", err)
	}

	// Open SQLite database for messages
	db, err := sql.Open("sqlite3", fmt.Sprintf("file:%s?_foreign_keys=on", dbPath))
	if err != nil {
		return nil, fmt.Errorf("failed to open message database: %v", err)
	}

	// Create tables if they don't exist
	_, err = db.Exec(`
		CREATE TABLE IF NOT EXISTS chats (
			jid TEXT PRIMARY KEY,
			name TEXT,
			last_message_time TIMESTAMP
		);
		
		CREATE TABLE IF NOT EXISTS messages (
			id TEXT,
			chat_jid TEXT,
			sender TEXT,
			content TEXT,
			timestamp TIMESTAMP,
			is_from_me BOOLEAN,
			media_type TEXT,
			filename TEXT,
			url TEXT,
			direct_path TEXT,
			media_key BLOB,
			file_sha256 BLOB,
			file_enc_sha256 BLOB,
			file_length INTEGER,
			PRIMARY KEY (id, chat_jid),
			FOREIGN KEY (chat_jid) REFERENCES chats(jid)
		);

		-- Performance indexes for frequently queried columns
		CREATE INDEX IF NOT EXISTS idx_messages_chat_timestamp 
			ON messages(chat_jid, timestamp DESC);
		CREATE INDEX IF NOT EXISTS idx_messages_sender 
			ON messages(sender);
		CREATE INDEX IF NOT EXISTS idx_messages_content 
			ON messages(content COLLATE NOCASE);
		CREATE INDEX IF NOT EXISTS idx_chats_last_message_time 
			ON chats(last_message_time DESC);
	`)
	if err != nil {
		db.Close()
		return nil, fmt.Errorf("failed to create tables: %v", err)
	}

	// Migration: add direct_path column for databases created before it existed.
	// whatsmeow's Download builds the media request from direct_path alone, so
	// rows missing it cannot be downloaded (they 403). Ignore "duplicate column" errors.
	if _, err := db.Exec(`ALTER TABLE messages ADD COLUMN direct_path TEXT`); err != nil &&
		!strings.Contains(err.Error(), "duplicate column name") {
		db.Close()
		return nil, fmt.Errorf("failed to add direct_path column: %v", err)
	}

	return &MessageStore{db: db}, nil
}

// Close the database connection
func (store *MessageStore) Close() error {
	return store.db.Close()
}

// Store a chat in the database
func (store *MessageStore) StoreChat(jid, name string, lastMessageTime time.Time) error {
	_, err := store.db.Exec(
		"INSERT OR REPLACE INTO chats (jid, name, last_message_time) VALUES (?, ?, ?)",
		jid, name, lastMessageTime,
	)
	return err
}

// Store a message in the database
func (store *MessageStore) StoreMessage(id, chatJID, sender, content string, timestamp time.Time, isFromMe bool,
	mediaType, filename, url, directPath string, mediaKey, fileSHA256, fileEncSHA256 []byte, fileLength uint64) error {
	// Only store if there's actual content or media
	if content == "" && mediaType == "" {
		return nil
	}

	_, err := store.db.Exec(
		`INSERT OR REPLACE INTO messages
		(id, chat_jid, sender, content, timestamp, is_from_me, media_type, filename, url, direct_path, media_key, file_sha256, file_enc_sha256, file_length)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		id, chatJID, sender, content, timestamp, isFromMe, mediaType, filename, url, directPath, mediaKey, fileSHA256, fileEncSHA256, fileLength,
	)
	return err
}

// Get messages from a chat
func (store *MessageStore) GetMessages(chatJID string, limit int) ([]Message, error) {
	rows, err := store.db.Query(
		"SELECT sender, content, timestamp, is_from_me, media_type, filename FROM messages WHERE chat_jid = ? ORDER BY timestamp DESC LIMIT ?",
		chatJID, limit,
	)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	var messages []Message
	for rows.Next() {
		var msg Message
		var timestamp time.Time
		err := rows.Scan(&msg.Sender, &msg.Content, &timestamp, &msg.IsFromMe, &msg.MediaType, &msg.Filename)
		if err != nil {
			return nil, err
		}
		msg.Time = timestamp
		messages = append(messages, msg)
	}

	return messages, nil
}

// Get all chats
func (store *MessageStore) GetChats() (map[string]time.Time, error) {
	rows, err := store.db.Query("SELECT jid, last_message_time FROM chats ORDER BY last_message_time DESC")
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	chats := make(map[string]time.Time)
	for rows.Next() {
		var jid string
		var lastMessageTime time.Time
		err := rows.Scan(&jid, &lastMessageTime)
		if err != nil {
			return nil, err
		}
		chats[jid] = lastMessageTime
	}

	return chats, nil
}

// Extract text content from a message
func extractTextContent(msg *waProto.Message) string {
	if msg == nil {
		return ""
	}

	// Try to get text content
	if text := msg.GetConversation(); text != "" {
		return text
	} else if extendedText := msg.GetExtendedTextMessage(); extendedText != nil {
		return extendedText.GetText()
	}

	// Extract captions from media messages
	if img := msg.GetImageMessage(); img != nil {
		if caption := img.GetCaption(); caption != "" {
			return caption
		}
	}
	if vid := msg.GetVideoMessage(); vid != nil {
		if caption := vid.GetCaption(); caption != "" {
			return caption
		}
	}
	if doc := msg.GetDocumentMessage(); doc != nil {
		if caption := doc.GetCaption(); caption != "" {
			return caption
		}
	}

	return ""
}

// extractQuotedMessage extracts quoted/replied-to message info from ContextInfo
func extractQuotedMessage(msg *waProto.Message) (stanzaID string, participant string, quotedText string) {
	if msg == nil {
		return "", "", ""
	}

	// Helper to extract from a ContextInfo
	extractCtx := func(ctx *waProto.ContextInfo) bool {
		if ctx == nil {
			return false
		}
		stanzaID = ctx.GetStanzaID()
		participant = ctx.GetParticipant()
		if quoted := ctx.GetQuotedMessage(); quoted != nil {
			quotedText = extractTextContent(quoted)
		}
		return stanzaID != ""
	}

	// Path 1: text reply (ExtendedTextMessage)
	if extendedText := msg.GetExtendedTextMessage(); extendedText != nil {
		if extractCtx(extendedText.GetContextInfo()) {
			return stanzaID, participant, quotedText
		}
	}

	// Path 2: image with caption that is itself a reply
	if img := msg.GetImageMessage(); img != nil {
		if extractCtx(img.GetContextInfo()) {
			return stanzaID, participant, quotedText
		}
	}

	// Path 3: video with caption that is itself a reply
	if vid := msg.GetVideoMessage(); vid != nil {
		if extractCtx(vid.GetContextInfo()) {
			return stanzaID, participant, quotedText
		}
	}

	// Path 4: document with caption that is itself a reply
	if doc := msg.GetDocumentMessage(); doc != nil {
		if extractCtx(doc.GetContextInfo()) {
			return stanzaID, participant, quotedText
		}
	}

	return "", "", ""
}

// albumParentID returns the id shared by every photo and video sent as one
// album, or "". Each arrives as a message of its own and only one carries the
// caption, so this is the only thing that says they were sent together.
func albumParentID(msg *waProto.Message) string {
	assoc := msg.GetMessageContextInfo().GetMessageAssociation()
	if assoc.GetAssociationType() != waE2E.MessageAssociation_MEDIA_ALBUM {
		return ""
	}
	return assoc.GetParentMessageKey().GetID()
}

// documentMIME is the type a document is sent as. Without it WhatsApp shows a
// nameless blob the phone offers no app for.
func documentMIME(path string) string {
	if t := mime.TypeByExtension(strings.ToLower(filepath.Ext(path))); t != "" {
		return t
	}
	return "application/octet-stream"
}

// SendMessageResponse represents the response for the send message API
type SendMessageResponse struct {
	Success bool   `json:"success"`
	Message string `json:"message"`
}

// SendPresenceRequest represents the request body for the chat presence API
type SendPresenceRequest struct {
	Recipient string `json:"recipient"`
	State     string `json:"state"`           // "composing" or "paused"
	Media     string `json:"media,omitempty"` // "" (text) or "audio"
}

// SendMessageRequest represents the request body for the send message API
type SendMessageRequest struct {
	Recipient     string `json:"recipient"`
	Message       string `json:"message"`
	MediaPath     string `json:"media_path,omitempty"`
	ReplyTo       string `json:"reply_to,omitempty"`
	ReplyToSender string `json:"reply_to_sender,omitempty"`
}

// resolveRecipientJID turns an API "recipient" (bare phone number, plain JID or
// @lid) into a JID that can be addressed. LID is a privacy-focused identifier
// that cannot be used for sending directly, so it is mapped back to the real
// phone number JID via the store.
func resolveRecipientJID(client *whatsmeow.Client, recipient string) (types.JID, error) {
	// Bare phone number
	if !strings.Contains(recipient, "@") {
		return types.JID{User: recipient, Server: "s.whatsapp.net"}, nil
	}

	if !strings.HasSuffix(recipient, "@lid") {
		jid, err := types.ParseJID(recipient)
		if err != nil {
			return types.JID{}, fmt.Errorf("error parsing JID: %v", err)
		}
		return jid, nil
	}

	lidJID, parseErr := types.ParseJID(recipient)
	if parseErr != nil {
		return types.JID{}, fmt.Errorf("error parsing LID JID: %v", parseErr)
	}

	pnJID, lookupErr := client.Store.LIDs.GetPNForLID(context.Background(), lidJID)
	if lookupErr != nil {
		// Fallback: try using the LID user part as phone number (might work in some cases)
		fmt.Printf("[WARN] Could not resolve LID to PN: %v. Trying fallback with user part.\n", lookupErr)
		user := strings.TrimSuffix(recipient, "@lid")
		fallback := types.JID{User: user, Server: "s.whatsapp.net"}
		fmt.Printf("[DEBUG] Fallback: Using user part as phone: %s -> %s\n", recipient, fallback.String())
		return fallback, nil
	}

	fmt.Printf("[DEBUG] Resolved LID to PN: %s -> %s\n", recipient, pnJID.String())
	return pnJID, nil
}

// sendChatPresence publishes a typing indicator ("composing") or clears it
// ("paused") for a chat, so a slow model run looks intentional to the user.
func sendChatPresence(client *whatsmeow.Client, recipient string, state string, media string) (bool, string) {
	if !client.IsConnected() {
		return false, "Not connected to WhatsApp"
	}

	var presence types.ChatPresence
	switch state {
	case "composing":
		presence = types.ChatPresenceComposing
	case "paused":
		presence = types.ChatPresencePaused
	default:
		return false, fmt.Sprintf("Invalid presence state: %s (want composing or paused)", state)
	}

	presenceMedia := types.ChatPresenceMediaText
	if media == "audio" {
		presenceMedia = types.ChatPresenceMediaAudio
	}

	recipientJID, err := resolveRecipientJID(client, recipient)
	if err != nil {
		return false, err.Error()
	}

	// Chat presence is only broadcast while we are marked available, and the
	// server needs our push name. Cheap enough to (re)assert every time.
	if presence == types.ChatPresenceComposing {
		if err := client.SendPresence(context.Background(), types.PresenceAvailable); err != nil {
			fmt.Printf("[WARN] Could not send available presence: %v\n", err)
		}
	}

	if err := client.SendChatPresence(context.Background(), recipientJID, presence, presenceMedia); err != nil {
		return false, fmt.Sprintf("Error sending chat presence: %v", err)
	}
	return true, fmt.Sprintf("Presence %s sent to %s", state, recipientJID.String())
}

// quotedMessage rebuilds a stored message for the quote above a reply.
//
// WhatsApp draws the quote from the copy the reply carries and never looks the
// original up, so an empty copy is an empty box. Only the named chats are
// searched: a quote must not show one conversation's words in another.
func (store *MessageStore) quotedMessage(id string, chatJIDs ...string) *waProto.Message {
	for _, chatJID := range chatJIDs {
		var content, mediaType, filename, url, directPath string
		var mediaKey, sha, encSHA []byte
		var length uint64
		err := store.db.QueryRow(
			`SELECT COALESCE(content, ''), COALESCE(media_type, ''), COALESCE(filename, ''), COALESCE(url, ''),
				COALESCE(direct_path, ''), media_key, file_sha256, file_enc_sha256, COALESCE(file_length, 0)
			FROM messages WHERE id = ? AND chat_jid = ?`, id, chatJID,
		).Scan(&content, &mediaType, &filename, &url, &directPath, &mediaKey, &sha, &encSHA, &length)
		if err != nil {
			continue
		}
		switch mediaType {
		case "image":
			return &waProto.Message{ImageMessage: &waProto.ImageMessage{
				Caption: proto.String(content), Mimetype: proto.String("image/jpeg"),
				URL: proto.String(url), DirectPath: proto.String(directPath), MediaKey: mediaKey,
				FileSHA256: sha, FileEncSHA256: encSHA, FileLength: proto.Uint64(length),
			}}
		case "video":
			return &waProto.Message{VideoMessage: &waProto.VideoMessage{
				Caption: proto.String(content), Mimetype: proto.String("video/mp4"),
				URL: proto.String(url), DirectPath: proto.String(directPath), MediaKey: mediaKey,
				FileSHA256: sha, FileEncSHA256: encSHA, FileLength: proto.Uint64(length),
			}}
		case "audio":
			return &waProto.Message{AudioMessage: &waProto.AudioMessage{
				Mimetype: proto.String("audio/ogg; codecs=opus"), PTT: proto.Bool(true),
				URL: proto.String(url), DirectPath: proto.String(directPath), MediaKey: mediaKey,
				FileSHA256: sha, FileEncSHA256: encSHA, FileLength: proto.Uint64(length),
			}}
		case "document":
			return &waProto.Message{DocumentMessage: &waProto.DocumentMessage{
				Caption: proto.String(content), Mimetype: proto.String(documentMIME(filename)),
				Title: proto.String(filename), FileName: proto.String(filename),
				URL: proto.String(url), DirectPath: proto.String(directPath), MediaKey: mediaKey,
				FileSHA256: sha, FileEncSHA256: encSHA, FileLength: proto.Uint64(length),
			}}
		}
		return &waProto.Message{Conversation: proto.String(content)}
	}
	return &waProto.Message{Conversation: proto.String("")}
}

// storeSentMedia keeps a file this bridge sent, so that a reply to it can find it.
//
// WhatsApp does not echo a message back to the device that sent it, and a reply
// carries only the id of a file, so without this a reply to one leads nowhere.
// Text needs none of it: a reply brings the words along.
func (store *MessageStore) storeSentMedia(id, chatJID, sender string, at time.Time, msg *waProto.Message) error {
	// Never StoreChat, which would replace the chat's name.
	if _, err := store.db.Exec(
		"INSERT OR IGNORE INTO chats (jid, name, last_message_time) VALUES (?, ?, ?)", chatJID, chatJID, at,
	); err != nil {
		return err
	}
	mediaType, filename, url, directPath, mediaKey, sha, encSHA, length := extractMediaInfo(msg)
	return store.StoreMessage(id, chatJID, sender, extractTextContent(msg), at, true,
		mediaType, filename, url, directPath, mediaKey, sha, encSHA, length)
}

// Function to send a WhatsApp message
func sendWhatsAppMessage(client *whatsmeow.Client, messageStore *MessageStore, recipient string, message string, mediaPath string, replyTo string, replyToSender string) (bool, string) {
	if !client.IsConnected() {
		return false, "Not connected to WhatsApp"
	}

	recipientJID, err := resolveRecipientJID(client, recipient)
	if err != nil {
		return false, err.Error()
	}

	msg := &waProto.Message{}

	// Media quotes the message it answers just as text does.
	var quote *waProto.ContextInfo
	if replyTo != "" {
		quote = &waProto.ContextInfo{
			StanzaID:      proto.String(replyTo),
			Participant:   proto.String(replyToSender),
			QuotedMessage: messageStore.quotedMessage(replyTo, recipient, recipientJID.String()),
		}
	}

	// Check if we have media to send
	if mediaPath != "" {
		// Read media file
		mediaData, err := os.ReadFile(mediaPath)
		if err != nil {
			return false, fmt.Sprintf("Error reading media file: %v", err)
		}

		// Determine media type and mime type based on file extension
		fileExt := strings.ToLower(mediaPath[strings.LastIndex(mediaPath, ".")+1:])
		var mediaType whatsmeow.MediaType
		var mimeType string

		// Handle different media types
		switch fileExt {
		// Image types
		case "jpg", "jpeg":
			mediaType = whatsmeow.MediaImage
			mimeType = "image/jpeg"
		case "png":
			mediaType = whatsmeow.MediaImage
			mimeType = "image/png"
		case "gif":
			mediaType = whatsmeow.MediaImage
			mimeType = "image/gif"
		case "webp":
			mediaType = whatsmeow.MediaImage
			mimeType = "image/webp"

		// Audio types
		case "ogg":
			mediaType = whatsmeow.MediaAudio
			mimeType = "audio/ogg; codecs=opus"

		// Video types
		case "mp4":
			mediaType = whatsmeow.MediaVideo
			mimeType = "video/mp4"
		case "avi":
			mediaType = whatsmeow.MediaVideo
			mimeType = "video/avi"
		case "mov":
			mediaType = whatsmeow.MediaVideo
			mimeType = "video/quicktime"

		// Document types (for any other file type)
		default:
			mediaType = whatsmeow.MediaDocument
			mimeType = documentMIME(mediaPath)
		}

		// Upload media to WhatsApp servers
		resp, err := client.Upload(context.Background(), mediaData, mediaType)
		if err != nil {
			return false, fmt.Sprintf("Error uploading media: %v", err)
		}

		fmt.Println("Media uploaded", resp)

		// Create the appropriate message type based on media type
		switch mediaType {
		case whatsmeow.MediaImage:
			msg.ImageMessage = &waProto.ImageMessage{
				ContextInfo:   quote,
				Caption:       proto.String(message),
				Mimetype:      proto.String(mimeType),
				URL:           &resp.URL,
				DirectPath:    &resp.DirectPath,
				MediaKey:      resp.MediaKey,
				FileEncSHA256: resp.FileEncSHA256,
				FileSHA256:    resp.FileSHA256,
				FileLength:    &resp.FileLength,
			}
		case whatsmeow.MediaAudio:
			// Handle ogg audio files
			var seconds uint32 = 30 // Default fallback
			var waveform []byte = nil

			// Try to analyze the ogg file
			if strings.Contains(mimeType, "ogg") {
				analyzedSeconds, analyzedWaveform, err := analyzeOggOpus(mediaData)
				if err == nil {
					seconds = analyzedSeconds
					waveform = analyzedWaveform
				} else {
					return false, fmt.Sprintf("Failed to analyze Ogg Opus file: %v", err)
				}
			} else {
				fmt.Printf("Not an Ogg Opus file: %s\n", mimeType)
			}

			msg.AudioMessage = &waProto.AudioMessage{
				ContextInfo:   quote,
				Mimetype:      proto.String(mimeType),
				URL:           &resp.URL,
				DirectPath:    &resp.DirectPath,
				MediaKey:      resp.MediaKey,
				FileEncSHA256: resp.FileEncSHA256,
				FileSHA256:    resp.FileSHA256,
				FileLength:    &resp.FileLength,
				Seconds:       proto.Uint32(seconds),
				PTT:           proto.Bool(true),
				Waveform:      waveform,
			}
		case whatsmeow.MediaVideo:
			msg.VideoMessage = &waProto.VideoMessage{
				ContextInfo:   quote,
				Caption:       proto.String(message),
				Mimetype:      proto.String(mimeType),
				URL:           &resp.URL,
				DirectPath:    &resp.DirectPath,
				MediaKey:      resp.MediaKey,
				FileEncSHA256: resp.FileEncSHA256,
				FileSHA256:    resp.FileSHA256,
				FileLength:    &resp.FileLength,
			}
		case whatsmeow.MediaDocument:
			msg.DocumentMessage = &waProto.DocumentMessage{
				ContextInfo:   quote,
				Title:         proto.String(filepath.Base(mediaPath)),
				FileName:      proto.String(filepath.Base(mediaPath)),
				Caption:       proto.String(message),
				Mimetype:      proto.String(mimeType),
				URL:           &resp.URL,
				DirectPath:    &resp.DirectPath,
				MediaKey:      resp.MediaKey,
				FileEncSHA256: resp.FileEncSHA256,
				FileSHA256:    resp.FileSHA256,
				FileLength:    &resp.FileLength,
			}
		}
	} else {
		if replyTo != "" {
			// Use ExtendedTextMessage with ContextInfo for reply/quote
			msg.ExtendedTextMessage = &waProto.ExtendedTextMessage{
				Text:        proto.String(message),
				ContextInfo: quote,
			}
		} else {
			msg.Conversation = proto.String(message)
		}
	}

	// Send message
	sent, err := client.SendMessage(context.Background(), recipientJID, msg)

	if err != nil {
		return false, fmt.Sprintf("Error sending message: %v", err)
	}

	if mediaPath != "" {
		// The id the chat is known by here, not the number it was resolved to.
		chatJID := recipient
		if !strings.Contains(chatJID, "@") {
			chatJID = recipientJID.String()
		}
		if err := messageStore.storeSentMedia(sent.ID, chatJID, client.Store.ID.User, sent.Timestamp, msg); err != nil {
			fmt.Printf("[WARN] Sent, but could not be stored: %v\n", err)
		}
	}

	return true, fmt.Sprintf("Message sent to %s", recipient)
}

// Extract media info from a message
func extractMediaInfo(msg *waProto.Message) (mediaType string, filename string, url string, directPath string, mediaKey []byte, fileSHA256 []byte, fileEncSHA256 []byte, fileLength uint64) {
	if msg == nil {
		return "", "", "", "", nil, nil, nil, 0
	}

	// Check for image message
	if img := msg.GetImageMessage(); img != nil {
		return "image", "image_" + time.Now().Format("20060102_150405") + ".jpg",
			img.GetURL(), img.GetDirectPath(), img.GetMediaKey(), img.GetFileSHA256(), img.GetFileEncSHA256(), img.GetFileLength()
	}

	// Check for video message
	if vid := msg.GetVideoMessage(); vid != nil {
		return "video", "video_" + time.Now().Format("20060102_150405") + ".mp4",
			vid.GetURL(), vid.GetDirectPath(), vid.GetMediaKey(), vid.GetFileSHA256(), vid.GetFileEncSHA256(), vid.GetFileLength()
	}

	// Check for audio message
	if aud := msg.GetAudioMessage(); aud != nil {
		return "audio", "audio_" + time.Now().Format("20060102_150405") + ".ogg",
			aud.GetURL(), aud.GetDirectPath(), aud.GetMediaKey(), aud.GetFileSHA256(), aud.GetFileEncSHA256(), aud.GetFileLength()
	}

	// Check for document message
	if doc := msg.GetDocumentMessage(); doc != nil {
		filename := doc.GetFileName()
		if filename == "" {
			filename = "document_" + time.Now().Format("20060102_150405")
		}
		return "document", filename,
			doc.GetURL(), doc.GetDirectPath(), doc.GetMediaKey(), doc.GetFileSHA256(), doc.GetFileEncSHA256(), doc.GetFileLength()
	}

	return "", "", "", "", nil, nil, nil, 0
}

// Handle regular incoming messages with media support
func handleMessage(client *whatsmeow.Client, messageStore *MessageStore, msg *events.Message, logger waLog.Logger) {
	// Save message to database
	chatJID := msg.Info.Chat.String()
	sender := msg.Info.Sender.User

	// Get appropriate chat name (pass nil for conversation since we don't have one for regular messages)
	name := GetChatName(client, messageStore, msg.Info.Chat, chatJID, nil, sender, logger)

	// Update chat in database with the message timestamp (keeps last message time updated)
	err := messageStore.StoreChat(chatJID, name, msg.Info.Timestamp)
	if err != nil {
		logger.Warnf("Failed to store chat: %v", err)
	}

	// Extract text content
	content := extractTextContent(msg.Message)

	// Extract media info
	mediaType, filename, url, directPath, mediaKey, fileSHA256, fileEncSHA256, fileLength := extractMediaInfo(msg.Message)

	// Skip if there's no content and no media
	if content == "" && mediaType == "" {
		return
	}

	// Store message in database
	err = messageStore.StoreMessage(
		msg.Info.ID,
		chatJID,
		sender,
		content,
		msg.Info.Timestamp,
		msg.Info.IsFromMe,
		mediaType,
		filename,
		url,
		directPath,
		mediaKey,
		fileSHA256,
		fileEncSHA256,
		fileLength,
	)

	if err != nil {
		logger.Warnf("Failed to store message: %v", err)
	} else {
		// Log message reception
		timestamp := msg.Info.Timestamp.Format("2006-01-02 15:04:05")
		direction := "←"
		if msg.Info.IsFromMe {
			direction = "→"
		}

		// Log based on message type
		if mediaType != "" {
			fmt.Printf("[%s] %s %s: [%s: %s] %s\n", timestamp, direction, sender, mediaType, filename, content)
		} else if content != "" {
			fmt.Printf("[%s] %s %s: %s\n", timestamp, direction, sender, content)
		}

		// Resolve phone number from sender JID (handle LID format)
		phoneNumber := sender
		senderJIDStr := msg.Info.Sender.String()
		if strings.HasSuffix(senderJIDStr, "@lid") {
			// Try to resolve LID to actual phone number
			pnJID, lookupErr := client.Store.LIDs.GetPNForLID(context.Background(), msg.Info.Sender)
			if lookupErr != nil {
				logger.Warnf("Could not resolve LID to PN for sender %s: %v", senderJIDStr, lookupErr)
				// Fallback: use the sender user part
				phoneNumber = sender
			} else {
				phoneNumber = pnJID.User
			}
		}

		// Extract quoted/replied-to message context
		quotedID, quotedSender, quotedContent := extractQuotedMessage(msg.Message)

		// Send message details as POST to localhost:8081
		messageData := map[string]interface{}{
			"id":                     msg.Info.ID,
			"chat_jid":              chatJID,
			"chat_name":             name,
			"sender":                sender,
			"sender_jid":            msg.Info.Sender.String(),
			"phone_number":          phoneNumber,
			"content":               content,
			"timestamp":             msg.Info.Timestamp.Format(time.RFC3339),
			"is_from_me":            msg.Info.IsFromMe,
			"media_type":            mediaType,
			"filename":              filename,
			"url":                   url,
			"file_length":           fileLength,
			"quoted_message_id":     quotedID,
			"quoted_message_sender": quotedSender,
			"quoted_message_content": quotedContent,
			"album_id":               albumParentID(msg.Message),
		}

		jsonData, jsonErr := json.Marshal(messageData)
		if jsonErr != nil {
			logger.Warnf("Failed to marshal message data for POST: %v", jsonErr)
		} else {
			// Connect to Python agent via Unix domain socket
			agentSocketPath := getAgentSocketPath()
			conn, dialErr := net.Dial("unix", agentSocketPath)
			if dialErr != nil {
				logger.Warnf("Failed to connect to agent socket: %v", dialErr)
			} else {
				_, writeErr := conn.Write(jsonData)
				if writeErr != nil {
					logger.Warnf("Failed to write to agent socket: %v", writeErr)
				}
				conn.Close()
			}
		}
	}
}

// DownloadMediaRequest represents the request body for the download media API
type DownloadMediaRequest struct {
	MessageID string `json:"message_id"`
	ChatJID   string `json:"chat_jid"`
}

// DownloadMediaResponse represents the response for the download media API
type DownloadMediaResponse struct {
	Success  bool   `json:"success"`
	Message  string `json:"message"`
	Filename string `json:"filename,omitempty"`
	Path     string `json:"path,omitempty"`
}

// Store additional media info in the database
func (store *MessageStore) StoreMediaInfo(id, chatJID, url string, mediaKey, fileSHA256, fileEncSHA256 []byte, fileLength uint64) error {
	_, err := store.db.Exec(
		"UPDATE messages SET url = ?, media_key = ?, file_sha256 = ?, file_enc_sha256 = ?, file_length = ? WHERE id = ? AND chat_jid = ?",
		url, mediaKey, fileSHA256, fileEncSHA256, fileLength, id, chatJID,
	)
	return err
}

// Get media info from the database
func (store *MessageStore) GetMediaInfo(id, chatJID string) (string, string, string, string, []byte, []byte, []byte, uint64, error) {
	var mediaType, filename, url, directPath string
	var mediaKey, fileSHA256, fileEncSHA256 []byte
	var fileLength uint64

	err := store.db.QueryRow(
		"SELECT media_type, filename, url, COALESCE(direct_path, ''), media_key, file_sha256, file_enc_sha256, file_length FROM messages WHERE id = ? AND chat_jid = ?",
		id, chatJID,
	).Scan(&mediaType, &filename, &url, &directPath, &mediaKey, &fileSHA256, &fileEncSHA256, &fileLength)

	return mediaType, filename, url, directPath, mediaKey, fileSHA256, fileEncSHA256, fileLength, err
}

// MediaDownloader implements the whatsmeow.DownloadableMessage interface
type MediaDownloader struct {
	URL           string
	DirectPath    string
	MediaKey      []byte
	FileLength    uint64
	FileSHA256    []byte
	FileEncSHA256 []byte
	MediaType     whatsmeow.MediaType
}

// GetDirectPath implements the DownloadableMessage interface
func (d *MediaDownloader) GetDirectPath() string {
	return d.DirectPath
}

// GetURL implements the DownloadableMessage interface
func (d *MediaDownloader) GetURL() string {
	return d.URL
}

// GetMediaKey implements the DownloadableMessage interface
func (d *MediaDownloader) GetMediaKey() []byte {
	return d.MediaKey
}

// GetFileLength implements the DownloadableMessage interface
func (d *MediaDownloader) GetFileLength() uint64 {
	return d.FileLength
}

// GetFileSHA256 implements the DownloadableMessage interface
func (d *MediaDownloader) GetFileSHA256() []byte {
	return d.FileSHA256
}

// GetFileEncSHA256 implements the DownloadableMessage interface
func (d *MediaDownloader) GetFileEncSHA256() []byte {
	return d.FileEncSHA256
}

// GetMediaType implements the DownloadableMessage interface
func (d *MediaDownloader) GetMediaType() whatsmeow.MediaType {
	return d.MediaType
}

// mediaHMACLength is the number of trailing bytes of an encrypted media blob
// that hold the HMAC, matching whatsmeow's internal constant.
const mediaHMACLength = 10

// downloadAndDecryptURL fetches the encrypted media blob from the pre-signed CDN
// URL and decrypts it using the same scheme as whatsmeow: HKDF-expand the media
// key, verify the HMAC, AES-CBC decrypt, then verify the plaintext SHA-256.
func downloadAndDecryptURL(url string, mediaKey, fileEncSHA256, fileSHA256 []byte, mediaType whatsmeow.MediaType) ([]byte, error) {
	req, err := http.NewRequest(http.MethodGet, url, nil)
	if err != nil {
		return nil, fmt.Errorf("failed to build request: %w", err)
	}
	// Mirror the headers whatsmeow sets on media requests.
	req.Header.Set("Origin", "https://web.whatsapp.com")
	req.Header.Set("Referer", "https://web.whatsapp.com/")

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("download failed with status code %d", resp.StatusCode)
	}

	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	if len(fileEncSHA256) == 32 && sha256.Sum256(data) != *(*[32]byte)(fileEncSHA256) {
		return nil, fmt.Errorf("encrypted file sha256 mismatch")
	}
	if len(data) <= mediaHMACLength {
		return nil, fmt.Errorf("downloaded file too short: %d bytes", len(data))
	}

	// Derive iv/cipherKey/macKey from the media key (matches whatsmeow getMediaKeys).
	expanded := hkdfutil.SHA256(mediaKey, nil, []byte(mediaType), 112)
	iv, cipherKey, macKey := expanded[:16], expanded[16:48], expanded[48:80]

	ciphertext, mac := data[:len(data)-mediaHMACLength], data[len(data)-mediaHMACLength:]
	h := hmac.New(sha256.New, macKey)
	h.Write(iv)
	h.Write(ciphertext)
	if !hmac.Equal(h.Sum(nil)[:mediaHMACLength], mac) {
		return nil, fmt.Errorf("media hmac mismatch")
	}

	plaintext, err := cbcutil.Decrypt(cipherKey, iv, ciphertext)
	if err != nil {
		return nil, fmt.Errorf("failed to decrypt media: %w", err)
	}
	if len(fileSHA256) == 32 && sha256.Sum256(plaintext) != *(*[32]byte)(fileSHA256) {
		return nil, fmt.Errorf("decrypted file sha256 mismatch")
	}
	return plaintext, nil
}

// Function to download media from a message
func downloadMedia(client *whatsmeow.Client, messageStore *MessageStore, messageID, chatJID string) (bool, string, string, string, error) {
	// Query the database for the message
	var mediaType, filename, url, directPath string
	var mediaKey, fileSHA256, fileEncSHA256 []byte
	var fileLength uint64
	var err error

	// First, check if we already have this file
	chatDir := filepath.Join(getStoreDir(), strings.ReplaceAll(chatJID, ":", "_"))
	localPath := ""

	// Get media info from the database
	mediaType, filename, url, directPath, mediaKey, fileSHA256, fileEncSHA256, fileLength, err = messageStore.GetMediaInfo(messageID, chatJID)

	if err != nil {
		// Try to get basic info if extended info isn't available
		err = messageStore.db.QueryRow(
			"SELECT media_type, filename FROM messages WHERE id = ? AND chat_jid = ?",
			messageID, chatJID,
		).Scan(&mediaType, &filename)

		if err != nil {
			return false, "", "", "", fmt.Errorf("failed to find message: %v", err)
		}
	}

	// Check if this is a media message
	if mediaType == "" {
		return false, "", "", "", fmt.Errorf("not a media message")
	}

	// Generate a local path for the file
	localPath, err = mediaPathFor(chatDir, messageID, filename)
	if err != nil {
		return false, "", "", "", err
	}

	// Saved before each message had a directory, and perhaps gone from WhatsApp since.
	if old := filepath.Join(chatDir, filepath.Base(localPath)); hasSHA256(old, fileSHA256) {
		localPath = old
	}

	// Get absolute path
	absPath, err := filepath.Abs(localPath)
	if err != nil {
		return false, "", "", "", fmt.Errorf("failed to get absolute path: %v", err)
	}

	// Check if file already exists
	if _, err := os.Stat(localPath); err == nil {
		// File exists, return it
		return true, mediaType, filename, absPath, nil
	}

	// If we don't have all the media info we need, we can't download
	if url == "" || len(mediaKey) == 0 || len(fileSHA256) == 0 || len(fileEncSHA256) == 0 || fileLength == 0 {
		return false, "", "", "", fmt.Errorf("incomplete media information for download")
	}

	fmt.Printf("Attempting to download media for message %s in chat %s...\n", messageID, chatJID)

	// Map our media type string to whatsmeow's MediaType. The MediaType value is
	// also the HKDF app-info string used to derive the media decryption keys.
	var waMediaType whatsmeow.MediaType
	switch mediaType {
	case "image":
		waMediaType = whatsmeow.MediaImage
	case "video":
		waMediaType = whatsmeow.MediaVideo
	case "audio":
		waMediaType = whatsmeow.MediaAudio
	case "document":
		waMediaType = whatsmeow.MediaDocument
	default:
		return false, "", "", "", fmt.Errorf("unsupported media type: %s", mediaType)
	}

	// Primary path: download the encrypted blob from the pre-signed CDN URL and
	// decrypt it locally. whatsmeow's client.Download ignores this URL and instead
	// rebuilds the request from direct_path against a media-conn host, which 403s
	// for WhatsApp's newer "mms3" media (the o1/v/t24 URLs). The pre-signed URL
	// downloads fine with a plain GET, so we use it directly and only fall back to
	// whatsmeow (e.g. if the URL has expired) when it fails.
	mediaData, err := downloadAndDecryptURL(url, mediaKey, fileEncSHA256, fileSHA256, waMediaType)
	if err != nil {
		fmt.Printf("Direct URL download failed for %s (%v), falling back to whatsmeow client...\n", messageID, err)

		// whatsmeow's Download builds the request from direct_path alone, so prefer
		// the real direct_path captured from the message, falling back to deriving
		// it from the URL only for older rows stored before we captured it.
		if directPath == "" {
			directPath = extractDirectPathFromURL(url)
		}

		downloader := &MediaDownloader{
			URL:           url,
			DirectPath:    directPath,
			MediaKey:      mediaKey,
			FileLength:    fileLength,
			FileSHA256:    fileSHA256,
			FileEncSHA256: fileEncSHA256,
			MediaType:     waMediaType,
		}

		mediaData, err = client.Download(context.Background(), downloader)
		if err != nil {
			return false, "", "", "", fmt.Errorf("failed to download media: %v", err)
		}
	}

	// Save the downloaded media to file
	if err := os.MkdirAll(filepath.Dir(localPath), 0755); err != nil {
		return false, "", "", "", fmt.Errorf("failed to create media directory: %v", err)
	}
	if err := os.WriteFile(localPath, mediaData, 0644); err != nil {
		return false, "", "", "", fmt.Errorf("failed to save media file: %v", err)
	}

	fmt.Printf("Successfully downloaded %s media to %s (%d bytes)\n", mediaType, absPath, len(mediaData))
	return true, mediaType, filename, absPath, nil
}

// mediaPathFor is where a message's media is kept: a directory per message.
//
// A document keeps the name its sender gave it. Saved straight into the chat's
// directory, a second "report.pdf" was answered with the first one, and a name
// such as "../../.bashrc" was written wherever it pointed.
func mediaPathFor(chatDir, messageID, filename string) (string, error) {
	// Both separators: the sender may be on Windows.
	base := filepath.Base(strings.ReplaceAll(filename, "\\", "/"))
	id := filepath.Base(strings.ReplaceAll(messageID, "\\", "/"))
	for _, part := range []string{base, id} {
		if part == "" || part == "." || part == ".." || part == "/" || strings.ContainsRune(part, 0) {
			return "", fmt.Errorf("unusable media name %q for message %q", filename, messageID)
		}
	}
	return filepath.Join(chatDir, id, base), nil
}

// hasSHA256 reports whether path is a file with exactly these contents.
func hasSHA256(path string, want []byte) bool {
	data, err := os.ReadFile(path)
	if err != nil || len(want) == 0 {
		return false
	}
	got := sha256.Sum256(data)
	return bytes.Equal(got[:], want)
}

// Extract direct path from a WhatsApp media URL.
//
// Fallback for legacy rows stored before we captured the protobuf direct_path.
// whatsmeow's Download appends "&hash=...&mms-type=..." to the direct path and
// downloads from an authenticated media host, so the path MUST keep its query
// string (?ccb=...&_nc_sid=...). Stripping the whole query produced a malformed
// URL ("/path&hash=...") that the media host rejected with HTTP 403.
//
// We keep the query but drop the per-URL CDN signing tokens (oh/oe), which are
// scoped to the original mmg.whatsapp.net URL and are not part of the real
// protobuf direct path.
func extractDirectPathFromURL(url string) string {
	// Example URL: https://mmg.whatsapp.net/v/t62.7118-24/..._n.enc?ccb=11-4&oh=...&oe=...&_nc_sid=...&mms3=true

	// Find the path part after the domain
	parts := strings.SplitN(url, ".net/", 2)
	if len(parts) < 2 {
		return url // Return original URL if parsing fails
	}

	pathPart := parts[1]

	// Split path and query, then rebuild the query without the oh/oe signing tokens.
	pathAndQuery := strings.SplitN(pathPart, "?", 2)
	path := pathAndQuery[0]
	if len(pathAndQuery) < 2 {
		return "/" + path
	}

	var kept []string
	for _, param := range strings.Split(pathAndQuery[1], "&") {
		key := strings.SplitN(param, "=", 2)[0]
		if key == "oh" || key == "oe" {
			continue
		}
		kept = append(kept, param)
	}

	if len(kept) == 0 {
		return "/" + path
	}
	return "/" + path + "?" + strings.Join(kept, "&")
}

// getRuntimeDir returns the directory holding the Unix sockets.
// $XDG_RUNTIME_DIR is per-user and mode 700, unlike world-writable /tmp.
// Mirrored in agent/config.py (runtime_dir) and start_services.sh.
func getRuntimeDir() string {
	xdg := strings.Trim(os.Getenv("XDG_RUNTIME_DIR"), `"'`)
	if xdg != "" {
		if info, err := os.Stat(xdg); err == nil && info.IsDir() {
			return xdg
		}
	}
	return "/tmp"
}

func instanceGUID() string {
	guid := strings.Trim(os.Getenv("INSTANCE_GUID"), `"'`)
	if guid == "" {
		guid = "default"
	}
	return guid
}

// Get socket paths from environment with defaults (supports multi-instance via INSTANCE_GUID)
func getBridgeSocketPath() string {
	if path := os.Getenv("BRIDGE_SOCKET_PATH"); path != "" {
		return strings.Trim(path, `"'`)
	}
	return filepath.Join(getRuntimeDir(), fmt.Sprintf("whatsapp-bridge-%s.sock", instanceGUID()))
}

func getAgentSocketPath() string {
	if path := os.Getenv("AGENT_SOCKET_PATH"); path != "" {
		return strings.Trim(path, `"'`)
	}
	return filepath.Join(getRuntimeDir(), fmt.Sprintf("whatsapp-leo-%s.sock", instanceGUID()))
}

// Start a REST API server to expose the WhatsApp client functionality via Unix socket
func startRESTServer(client *whatsmeow.Client, messageStore *MessageStore, port int) {
	// Create a new ServeMux for routing
	mux := http.NewServeMux()

	// Handler for sending messages
	mux.HandleFunc("/api/send", func(w http.ResponseWriter, r *http.Request) {
		// Only allow POST requests
		if r.Method != http.MethodPost {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}

		// Parse the request body
		var req SendMessageRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, "Invalid request format", http.StatusBadRequest)
			return
		}

		// Validate request
		if req.Recipient == "" {
			http.Error(w, "Recipient is required", http.StatusBadRequest)
			return
		}

		if req.Message == "" && req.MediaPath == "" {
			http.Error(w, "Message or media path is required", http.StatusBadRequest)
			return
		}

		fmt.Println("Received request to send message", req.Message, req.MediaPath)

		// Send the message
		success, message := sendWhatsAppMessage(client, messageStore, req.Recipient, req.Message, req.MediaPath, req.ReplyTo, req.ReplyToSender)
		fmt.Println("Message sent", success, message)
		// Set response headers
		w.Header().Set("Content-Type", "application/json")

		// Set appropriate status code
		if !success {
			w.WriteHeader(http.StatusInternalServerError)
		}

		// Send response
		json.NewEncoder(w).Encode(SendMessageResponse{
			Success: success,
			Message: message,
		})
	})

	// Handler for the typing indicator
	mux.HandleFunc("/api/presence", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}

		var req SendPresenceRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, "Invalid request format", http.StatusBadRequest)
			return
		}

		if req.Recipient == "" {
			http.Error(w, "Recipient is required", http.StatusBadRequest)
			return
		}
		if req.State == "" {
			req.State = "composing"
		}

		success, message := sendChatPresence(client, req.Recipient, req.State, req.Media)

		w.Header().Set("Content-Type", "application/json")
		if !success {
			w.WriteHeader(http.StatusInternalServerError)
		}
		json.NewEncoder(w).Encode(SendMessageResponse{
			Success: success,
			Message: message,
		})
	})

	// Handler for downloading media
	mux.HandleFunc("/api/download", func(w http.ResponseWriter, r *http.Request) {
		// Only allow POST requests
		if r.Method != http.MethodPost {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}

		// Parse the request body
		var req DownloadMediaRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, "Invalid request format", http.StatusBadRequest)
			return
		}

		// Validate request
		if req.MessageID == "" || req.ChatJID == "" {
			http.Error(w, "Message ID and Chat JID are required", http.StatusBadRequest)
			return
		}

		// Download the media
		success, mediaType, filename, path, err := downloadMedia(client, messageStore, req.MessageID, req.ChatJID)

		// Set response headers
		w.Header().Set("Content-Type", "application/json")

		// Handle download result
		if !success || err != nil {
			errMsg := "Unknown error"
			if err != nil {
				errMsg = err.Error()
			}

			w.WriteHeader(http.StatusInternalServerError)
			json.NewEncoder(w).Encode(DownloadMediaResponse{
				Success: false,
				Message: fmt.Sprintf("Failed to download media: %s", errMsg),
			})
			return
		}

		// Send successful response
		json.NewEncoder(w).Encode(DownloadMediaResponse{
			Success:  true,
			Message:  fmt.Sprintf("Successfully downloaded %s media", mediaType),
			Filename: filename,
			Path:     path,
		})
	})

	// Remove existing socket file if it exists
	bridgeSocketPath := getBridgeSocketPath()
	if err := os.Remove(bridgeSocketPath); err != nil && !os.IsNotExist(err) {
		fmt.Printf("Warning: Failed to remove existing socket file: %v\n", err)
	}

	// Create Unix domain socket listener
	listener, err := net.Listen("unix", bridgeSocketPath)
	if err != nil {
		fmt.Printf("Failed to create Unix socket: %v\n", err)
		return
	}

	// Owner-only: the agent runs as the same user, and this socket accepts
	// send/download requests that must not be reachable by other local users.
	if err := os.Chmod(bridgeSocketPath, 0600); err != nil {
		fmt.Printf("Warning: Failed to set socket permissions: %v\n", err)
	}

	fmt.Printf("Starting REST API server on Unix socket %s...\n", bridgeSocketPath)

	// Run server in a goroutine so it doesn't block
	go func() {
		server := &http.Server{
			Handler:      mux,
			ReadTimeout:  10 * time.Second,
			// Covers the upload to WhatsApp, not only writing the answer.
			WriteTimeout: 5 * time.Minute,
			IdleTimeout:  120 * time.Second,
		}
		if err := server.Serve(listener); err != nil {
			fmt.Printf("REST API server error: %v\n", err)
		}
	}()
}

func main() {
	// Set up logger
	logger := waLog.Stdout("Client", "INFO", true)
	logger.Infof("Starting WhatsApp client...")

	// Create database connection for storing session data
	dbLog := waLog.Stdout("Database", "INFO", true)

	// Create directory for database if it doesn't exist. This used to create a
	// stray "store" beside the binary while the session DB was written to
	// ../../store, so a fresh checkout only worked by accident.
	if err := os.MkdirAll(getStoreDir(), 0755); err != nil {
		logger.Errorf("Failed to create store directory: %v", err)
		return
	}

	whatsappDBPath := filepath.Join(getStoreDir(), "whatsapp.db")
	container, err := sqlstore.New(context.Background(), "sqlite3", fmt.Sprintf("file:%s?_foreign_keys=on", whatsappDBPath), dbLog)
	if err != nil {
		logger.Errorf("Failed to connect to database: %v", err)
		return
	}

	// Get device store - This contains session information
	deviceStore, err := container.GetFirstDevice(context.Background())
	if err != nil {
		if err == sql.ErrNoRows {
			// No device exists, create one
			deviceStore = container.NewDevice()
			logger.Infof("Created new device")
		} else {
			logger.Errorf("Failed to get device: %v", err)
			return
		}
	}

	// Create client instance
	client := whatsmeow.NewClient(deviceStore, logger)
	if client == nil {
		logger.Errorf("Failed to create WhatsApp client")
		return
	}

	// Initialize message store
	messageStore, err := NewMessageStore()
	if err != nil {
		logger.Errorf("Failed to initialize message store: %v", err)
		return
	}
	defer messageStore.Close()

	// Setup event handling for messages and history sync
	client.AddEventHandler(func(evt interface{}) {
		switch v := evt.(type) {
		case *events.Message:
			// Process regular messages
			handleMessage(client, messageStore, v, logger)

		case *events.HistorySync:
			// Process history sync events
			handleHistorySync(client, messageStore, v, logger)

		case *events.Connected:
			logger.Infof("Connected to WhatsApp")

		case *events.LoggedOut:
			logger.Warnf("Device logged out, please scan QR code to log in again")
		}
	})

	// Create channel to track connection success
	connected := make(chan bool, 1)

	// Connect to WhatsApp
	if client.Store.ID == nil {
		// No ID stored, this is a new client, need to pair with phone
		qrChan, _ := client.GetQRChannel(context.Background())
		err = client.Connect()
		if err != nil {
			logger.Errorf("Failed to connect: %v", err)
			return
		}

		// Print QR code for pairing with phone
		for evt := range qrChan {
			if evt.Event == "code" {
				fmt.Println("\nScan this QR code with your WhatsApp app:")
				qrterminal.GenerateHalfBlock(evt.Code, qrterminal.L, os.Stdout)
			} else if evt.Event == "success" {
				connected <- true
				break
			}
		}

		// Wait for connection
		select {
		case <-connected:
			fmt.Println("\nSuccessfully connected and authenticated!")
		case <-time.After(3 * time.Minute):
			logger.Errorf("Timeout waiting for QR code scan")
			return
		}
	} else {
		// Already logged in, just connect
		err = client.Connect()
		if err != nil {
			logger.Errorf("Failed to connect: %v", err)
			return
		}
		connected <- true
	}

	// Wait a moment for connection to stabilize
	time.Sleep(2 * time.Second)

	if !client.IsConnected() {
		logger.Errorf("Failed to establish stable connection")
		return
	}

	fmt.Println("\n✓ Connected to WhatsApp! Type 'help' for commands.")

	// Start REST API server
	startRESTServer(client, messageStore, 8080)

	// Create a channel to keep the main goroutine alive
	exitChan := make(chan os.Signal, 1)
	signal.Notify(exitChan, syscall.SIGINT, syscall.SIGTERM)

	fmt.Println("REST server is running. Press Ctrl+C to disconnect and exit.")

	// Wait for termination signal
	<-exitChan

	fmt.Println("Disconnecting...")
	// Disconnect client
	client.Disconnect()
}

// GetChatName determines the appropriate name for a chat based on JID and other info
func GetChatName(client *whatsmeow.Client, messageStore *MessageStore, jid types.JID, chatJID string, conversation interface{}, sender string, logger waLog.Logger) string {
	// First, check if chat already exists in database with a name
	var existingName string
	err := messageStore.db.QueryRow("SELECT name FROM chats WHERE jid = ?", chatJID).Scan(&existingName)
	if err == nil && existingName != "" {
		// Chat exists with a name, use that
		logger.Infof("Using existing chat name for %s: %s", chatJID, existingName)
		return existingName
	}

	// Need to determine chat name
	var name string

	if jid.Server == "g.us" {
		// This is a group chat
		logger.Infof("Getting name for group: %s", chatJID)

		// Use conversation data if provided (from history sync)
		if conversation != nil {
			// Extract name from conversation if available
			// This uses type assertions to handle different possible types
			var displayName, convName *string
			// Try to extract the fields we care about regardless of the exact type
			v := reflect.ValueOf(conversation)
			if v.Kind() == reflect.Ptr && !v.IsNil() {
				v = v.Elem()

				// Try to find DisplayName field
				if displayNameField := v.FieldByName("DisplayName"); displayNameField.IsValid() && displayNameField.Kind() == reflect.Ptr && !displayNameField.IsNil() {
					dn := displayNameField.Elem().String()
					displayName = &dn
				}

				// Try to find Name field
				if nameField := v.FieldByName("Name"); nameField.IsValid() && nameField.Kind() == reflect.Ptr && !nameField.IsNil() {
					n := nameField.Elem().String()
					convName = &n
				}
			}

			// Use the name we found
			if displayName != nil && *displayName != "" {
				name = *displayName
			} else if convName != nil && *convName != "" {
				name = *convName
			}
		}

		// If we didn't get a name, try group info
		if name == "" {
			groupInfo, err := client.GetGroupInfo(context.Background(), jid)
			if err == nil && groupInfo.Name != "" {
				name = groupInfo.Name
			} else {
				// Fallback name for groups
				name = fmt.Sprintf("Group %s", jid.User)
			}
		}

		logger.Infof("Using group name: %s", name)
	} else {
		// This is an individual contact
		logger.Infof("Getting name for contact: %s", chatJID)

		// Just use contact info (full name)
		contact, err := client.Store.Contacts.GetContact(context.Background(), jid)
		if err == nil && contact.FullName != "" {
			name = contact.FullName
		} else if sender != "" {
			// Fallback to sender
			name = sender
		} else {
			// Last fallback to JID
			name = jid.User
		}

		logger.Infof("Using contact name: %s", name)
	}

	return name
}

// Handle history sync events
func handleHistorySync(client *whatsmeow.Client, messageStore *MessageStore, historySync *events.HistorySync, logger waLog.Logger) {
	fmt.Printf("Received history sync event with %d conversations\n", len(historySync.Data.Conversations))

	syncedCount := 0
	for _, conversation := range historySync.Data.Conversations {
		// Parse JID from the conversation
		if conversation.ID == nil {
			continue
		}

		chatJID := *conversation.ID

		// Try to parse the JID
		jid, err := types.ParseJID(chatJID)
		if err != nil {
			logger.Warnf("Failed to parse JID %s: %v", chatJID, err)
			continue
		}

		// Get appropriate chat name by passing the history sync conversation directly
		name := GetChatName(client, messageStore, jid, chatJID, conversation, "", logger)

		// Process messages
		messages := conversation.Messages
		if len(messages) > 0 {
			// Update chat with latest message timestamp
			latestMsg := messages[0]
			if latestMsg == nil || latestMsg.Message == nil {
				continue
			}

			// Get timestamp from message info
			timestamp := time.Time{}
			if ts := latestMsg.Message.GetMessageTimestamp(); ts != 0 {
				timestamp = time.Unix(int64(ts), 0)
			} else {
				continue
			}

			messageStore.StoreChat(chatJID, name, timestamp)

			// Store messages
			for _, msg := range messages {
				if msg == nil || msg.Message == nil {
					continue
				}

				// Extract text content
				var content string
				if msg.Message.Message != nil {
					if conv := msg.Message.Message.GetConversation(); conv != "" {
						content = conv
					} else if ext := msg.Message.Message.GetExtendedTextMessage(); ext != nil {
						content = ext.GetText()
					}
				}

				// Extract media info
				var mediaType, filename, url, directPath string
				var mediaKey, fileSHA256, fileEncSHA256 []byte
				var fileLength uint64

				if msg.Message.Message != nil {
					mediaType, filename, url, directPath, mediaKey, fileSHA256, fileEncSHA256, fileLength = extractMediaInfo(msg.Message.Message)
				}

				// Log the message content for debugging
				logger.Infof("Message content: %v, Media Type: %v", content, mediaType)

				// Skip messages with no content and no media
				if content == "" && mediaType == "" {
					continue
				}

				// Determine sender
				var sender string
				isFromMe := false
				if msg.Message.Key != nil {
					if msg.Message.Key.FromMe != nil {
						isFromMe = *msg.Message.Key.FromMe
					}
					if !isFromMe && msg.Message.Key.Participant != nil && *msg.Message.Key.Participant != "" {
						sender = *msg.Message.Key.Participant
					} else if isFromMe {
						sender = client.Store.ID.User
					} else {
						sender = jid.User
					}
				} else {
					sender = jid.User
				}

				// Store message
				msgID := ""
				if msg.Message.Key != nil && msg.Message.Key.ID != nil {
					msgID = *msg.Message.Key.ID
				}

				// Get message timestamp
				timestamp := time.Time{}
				if ts := msg.Message.GetMessageTimestamp(); ts != 0 {
					timestamp = time.Unix(int64(ts), 0)
				} else {
					continue
				}

				err = messageStore.StoreMessage(
					msgID,
					chatJID,
					sender,
					content,
					timestamp,
					isFromMe,
					mediaType,
					filename,
					url,
					directPath,
					mediaKey,
					fileSHA256,
					fileEncSHA256,
					fileLength,
				)
				if err != nil {
					logger.Warnf("Failed to store history message: %v", err)
				} else {
					syncedCount++
					// Log successful message storage
					if mediaType != "" {
						logger.Infof("Stored message: [%s] %s -> %s: [%s: %s] %s",
							timestamp.Format("2006-01-02 15:04:05"), sender, chatJID, mediaType, filename, content)
					} else {
						logger.Infof("Stored message: [%s] %s -> %s: %s",
							timestamp.Format("2006-01-02 15:04:05"), sender, chatJID, content)
					}
				}
			}
		}
	}

	fmt.Printf("History sync complete. Stored %d messages.\n", syncedCount)
}

// Request history sync from the server
func requestHistorySync(client *whatsmeow.Client) {
	if client == nil {
		fmt.Println("Client is not initialized. Cannot request history sync.")
		return
	}

	if !client.IsConnected() {
		fmt.Println("Client is not connected. Please ensure you are connected to WhatsApp first.")
		return
	}

	if client.Store.ID == nil {
		fmt.Println("Client is not logged in. Please scan the QR code first.")
		return
	}

	// Build and send a history sync request
	historyMsg := client.BuildHistorySyncRequest(nil, 100)
	if historyMsg == nil {
		fmt.Println("Failed to build history sync request.")
		return
	}

	_, err := client.SendMessage(context.Background(), types.JID{
		Server: "s.whatsapp.net",
		User:   "status",
	}, historyMsg)

	if err != nil {
		fmt.Printf("Failed to request history sync: %v\n", err)
	} else {
		fmt.Println("History sync requested. Waiting for server response...")
	}
}

// analyzeOggOpus tries to extract duration and generate a simple waveform from an Ogg Opus file
func analyzeOggOpus(data []byte) (duration uint32, waveform []byte, err error) {
	// Try to detect if this is a valid Ogg file by checking for the "OggS" signature
	// at the beginning of the file
	if len(data) < 4 || string(data[0:4]) != "OggS" {
		return 0, nil, fmt.Errorf("not a valid Ogg file (missing OggS signature)")
	}

	// Parse Ogg pages to find the last page with a valid granule position
	var lastGranule uint64
	var sampleRate uint32 = 48000 // Default Opus sample rate
	var preSkip uint16 = 0
	var foundOpusHead bool

	// Scan through the file looking for Ogg pages
	for i := 0; i < len(data); {
		// Check if we have enough data to read Ogg page header
		if i+27 >= len(data) {
			break
		}

		// Verify Ogg page signature
		if string(data[i:i+4]) != "OggS" {
			// Skip until next potential page
			i++
			continue
		}

		// Extract header fields
		granulePos := binary.LittleEndian.Uint64(data[i+6 : i+14])
		pageSeqNum := binary.LittleEndian.Uint32(data[i+18 : i+22])
		numSegments := int(data[i+26])

		// Extract segment table
		if i+27+numSegments >= len(data) {
			break
		}
		segmentTable := data[i+27 : i+27+numSegments]

		// Calculate page size
		pageSize := 27 + numSegments
		for _, segLen := range segmentTable {
			pageSize += int(segLen)
		}

		// Check if we're looking at an OpusHead packet (should be in first few pages)
		if !foundOpusHead && pageSeqNum <= 1 {
			// Look for "OpusHead" marker in this page
			pageData := data[i : i+pageSize]
			headPos := bytes.Index(pageData, []byte("OpusHead"))
			if headPos >= 0 && headPos+12 < len(pageData) {
				// Found OpusHead, extract sample rate and pre-skip
				// OpusHead format: Magic(8) + Version(1) + Channels(1) + PreSkip(2) + SampleRate(4) + ...
				headPos += 8 // Skip "OpusHead" marker
				// PreSkip is 2 bytes at offset 10
				if headPos+12 <= len(pageData) {
					preSkip = binary.LittleEndian.Uint16(pageData[headPos+10 : headPos+12])
					sampleRate = binary.LittleEndian.Uint32(pageData[headPos+12 : headPos+16])
					foundOpusHead = true
					fmt.Printf("Found OpusHead: sampleRate=%d, preSkip=%d\n", sampleRate, preSkip)
				}
			}
		}

		// Keep track of last valid granule position
		if granulePos != 0 {
			lastGranule = granulePos
		}

		// Move to next page
		i += pageSize
	}

	if !foundOpusHead {
		fmt.Println("Warning: OpusHead not found, using default values")
	}

	// Calculate duration based on granule position
	if lastGranule > 0 {
		// Formula for duration: (lastGranule - preSkip) / sampleRate
		durationSeconds := float64(lastGranule-uint64(preSkip)) / float64(sampleRate)
		duration = uint32(math.Ceil(durationSeconds))
		fmt.Printf("Calculated Opus duration from granule: %f seconds (lastGranule=%d)\n",
			durationSeconds, lastGranule)
	} else {
		// Fallback to rough estimation if granule position not found
		fmt.Println("Warning: No valid granule position found, using estimation")
		durationEstimate := float64(len(data)) / 2000.0 // Very rough approximation
		duration = uint32(durationEstimate)
	}

	// Make sure we have a reasonable duration (at least 1 second, at most 300 seconds)
	if duration < 1 {
		duration = 1
	} else if duration > 300 {
		duration = 300
	}

	// Generate waveform
	waveform = placeholderWaveform(duration)

	fmt.Printf("Ogg Opus analysis: size=%d bytes, calculated duration=%d sec, waveform=%d bytes\n",
		len(data), duration, len(waveform))

	return duration, waveform, nil
}

// min returns the smaller of x or y
func min(x, y int) int {
	if x < y {
		return x
	}
	return y
}

// placeholderWaveform generates a synthetic waveform for WhatsApp voice messages
// that appears natural with some variability based on the duration
func placeholderWaveform(duration uint32) []byte {
	// WhatsApp expects a 64-byte waveform for voice messages
	const waveformLength = 64
	waveform := make([]byte, waveformLength)

	// Seed the random number generator for consistent results with the same duration
	rand.Seed(int64(duration))

	// Create a more natural looking waveform with some patterns and variability
	// rather than completely random values

	// Base amplitude and frequency - longer messages get faster frequency
	baseAmplitude := 35.0
	frequencyFactor := float64(min(int(duration), 120)) / 30.0

	for i := range waveform {
		// Position in the waveform (normalized 0-1)
		pos := float64(i) / float64(waveformLength)

		// Create a wave pattern with some randomness
		// Use multiple sine waves of different frequencies for more natural look
		val := baseAmplitude * math.Sin(pos*math.Pi*frequencyFactor*8)
		val += (baseAmplitude / 2) * math.Sin(pos*math.Pi*frequencyFactor*16)

		// Add some randomness to make it look more natural
		val += (rand.Float64() - 0.5) * 15

		// Add some fade-in and fade-out effects
		fadeInOut := math.Sin(pos * math.Pi)
		val = val * (0.7 + 0.3*fadeInOut)

		// Center around 50 (typical voice baseline)
		val = val + 50

		// Ensure values stay within WhatsApp's expected range (0-100)
		if val < 0 {
			val = 0
		} else if val > 100 {
			val = 100
		}

		waveform[i] = byte(val)
	}

	return waveform
}

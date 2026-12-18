package main

import (
	"crypto/sha256"
	"os"
	"path/filepath"
	"testing"
	"time"

	waProto "go.mau.fi/whatsmeow/binary/proto"
	"go.mau.fi/whatsmeow/proto/waCommon"
	"go.mau.fi/whatsmeow/proto/waE2E"
	"google.golang.org/protobuf/proto"
)

func TestMediaPathStaysInItsOwnMessageDirectory(t *testing.T) {
	dir := filepath.Join("store", "123@lid")
	for name, want := range map[string]string{
		"report.pdf":          "report.pdf",
		"../../.bashrc":       ".bashrc",
		"/etc/cron.d/x":       "x",
		`..\..\evil.bat`:      "evil.bat",
		"Q3 results (1).xlsx": "Q3 results (1).xlsx",
	} {
		got, err := mediaPathFor(dir, "MSG1", name)
		if err != nil || got != filepath.Join(dir, "MSG1", want) {
			t.Errorf("mediaPathFor(%q) = %q, %v", name, got, err)
		}
	}
	for _, name := range []string{"", ".", "..", "a/..", "/", "nul\x00.txt"} {
		if got, err := mediaPathFor(dir, "MSG1", name); err == nil {
			t.Errorf("mediaPathFor(%q) = %q, want an error", name, got)
		}
	}
	if _, err := mediaPathFor(dir, "..", "a.pdf"); err == nil {
		t.Error("a message id of .. must be refused")
	}
}

// Two files of one name in one chat used to be one file: the first.
func TestMediaPathIsPerMessage(t *testing.T) {
	a, _ := mediaPathFor("d", "MSG1", "report.pdf")
	b, _ := mediaPathFor("d", "MSG2", "report.pdf")
	if a == b {
		t.Errorf("both messages were given %q", a)
	}
}

func TestDocumentCaptionAndReplyAreRead(t *testing.T) {
	msg := &waProto.Message{DocumentMessage: &waProto.DocumentMessage{
		Caption: proto.String("#hem summarise"),
		ContextInfo: &waProto.ContextInfo{
			StanzaID: proto.String("Q1"), Participant: proto.String("1@s.whatsapp.net"),
			QuotedMessage: &waProto.Message{Conversation: proto.String("earlier")},
		},
	}}
	if got := extractTextContent(msg); got != "#hem summarise" {
		t.Errorf("caption = %q", got)
	}
	id, who, text := extractQuotedMessage(msg)
	if id != "Q1" || who != "1@s.whatsapp.net" || text != "earlier" {
		t.Errorf("quoted = %q %q %q", id, who, text)
	}
}

func TestAlbumParentID(t *testing.T) {
	child := &waProto.Message{MessageContextInfo: &waE2E.MessageContextInfo{
		MessageAssociation: &waE2E.MessageAssociation{
			AssociationType:  waE2E.MessageAssociation_MEDIA_ALBUM.Enum(),
			ParentMessageKey: &waCommon.MessageKey{ID: proto.String("ALBUM1")},
		},
	}}
	if got := albumParentID(child); got != "ALBUM1" {
		t.Errorf("album = %q", got)
	}
	if got := albumParentID(&waProto.Message{}); got != "" {
		t.Errorf("a lone message has album %q", got)
	}
	if got := albumParentID(nil); got != "" {
		t.Errorf("nil message has album %q", got)
	}
	if got := documentMIME("/x/Report.PDF"); got != "application/pdf" {
		t.Errorf("pdf is sent as %q", got)
	}
	if got := documentMIME("/x/noext"); got != "application/octet-stream" {
		t.Errorf("unknown is sent as %q", got)
	}
}

// The old layout shared names between messages, so only the checksum says whose
// file it is.
func TestAnOldCopyIsUsedOnlyWhenItIsThatFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "report.pdf")
	if err := os.WriteFile(path, []byte("first"), 0o600); err != nil {
		t.Fatal(err)
	}
	first, second := sha256.Sum256([]byte("first")), sha256.Sum256([]byte("second"))
	if !hasSHA256(path, first[:]) {
		t.Error("the same file was refused")
	}
	if hasSHA256(path, second[:]) || hasSHA256(path, nil) || hasSHA256(path+"x", first[:]) {
		t.Error("another message's file was accepted")
	}
}

// WhatsApp draws a quote from the copy sent with the reply; it used to be empty.
func TestAReplyCarriesTheMessageItQuotes(t *testing.T) {
	t.Setenv("MESSAGES_DB_PATH", filepath.Join(t.TempDir(), "messages.db"))
	store, err := NewMessageStore()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	now := time.Now()
	if err := store.StoreChat("1@lid", "Test", now); err != nil {
		t.Fatal(err)
	}
	add := func(id, content, kind, name string) {
		if err := store.StoreMessage(id, "1@lid", "1", content, now, true, kind, name, "u", "/d",
			[]byte("k"), []byte("s"), []byte("e"), 9); err != nil {
			t.Fatal(err)
		}
	}
	add("T", "#hem what's my plan", "", "")
	add("I", "#hem what is this", "image", "i.jpg")
	add("V", "", "video", "v.mp4")
	add("A", "", "audio", "a.ogg")
	add("D", "#hem sum it up", "document", "Report.pdf")

	if got := store.quotedMessage("T", "other@lid", "1@lid").GetConversation(); got != "#hem what's my plan" {
		t.Errorf("text quote = %q", got)
	}
	if img := store.quotedMessage("I", "1@lid").GetImageMessage(); img.GetCaption() != "#hem what is this" || img.GetDirectPath() != "/d" {
		t.Errorf("image quote = %v", img)
	}
	if store.quotedMessage("V", "1@lid").GetVideoMessage() == nil || !store.quotedMessage("A", "1@lid").GetAudioMessage().GetPTT() {
		t.Error("video or voice note quoted as something else")
	}
	if doc := store.quotedMessage("D", "1@lid").GetDocumentMessage(); doc.GetFileName() != "Report.pdf" || doc.GetMimetype() != "application/pdf" {
		t.Errorf("document quote = %v", doc)
	}
	if got := store.quotedMessage("T", "other@lid"); got.GetConversation() != "" {
		t.Errorf("another chat was shown %q", got.GetConversation())
	}
}

// WhatsApp never echoes a sent file back, and a reply to one brings only its id.
func TestASentFileCanBeRepliedTo(t *testing.T) {
	t.Setenv("MESSAGES_DB_PATH", filepath.Join(t.TempDir(), "messages.db"))
	store, err := NewMessageStore()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	now := time.Now()
	if err := store.StoreChat("1@lid", "Sam", now); err != nil {
		t.Fatal(err)
	}
	video := &waProto.Message{VideoMessage: &waProto.VideoMessage{
		Caption: proto.String("_*(Hem)*_ Done."), URL: proto.String("u"), DirectPath: proto.String("/d"),
		MediaKey: []byte("k"), FileSHA256: []byte("s"), FileEncSHA256: []byte("e"), FileLength: proto.Uint64(9),
	}}
	for _, chat := range []string{"1@lid", "new@lid"} { // the second has never been seen
		if err := store.storeSentMedia("S-"+chat, chat, "1", now, video); err != nil {
			t.Fatal(err)
		}
		kind, _, url, path, key, sha, enc, length, err := store.GetMediaInfo("S-"+chat, chat)
		if err != nil || kind != "video" || url != "u" || path != "/d" || string(key) != "k" ||
			string(sha) != "s" || string(enc) != "e" || length != 9 {
			t.Errorf("%s: stored %q %q %q %d, %v", chat, kind, url, path, length, err)
		}
	}
	var name string
	if err := store.db.QueryRow("SELECT name FROM chats WHERE jid = '1@lid'").Scan(&name); err != nil || name != "Sam" {
		t.Errorf("the chat is now called %q, %v", name, err)
	}
}

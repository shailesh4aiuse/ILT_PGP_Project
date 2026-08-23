const uploadBtn = document.getElementById("upload-btn");
const fileInput = document.getElementById("file-input");
const uploadStatus = document.getElementById("upload-status");
const docList = document.getElementById("doc-list");
const askBtn = document.getElementById("ask-btn");
const questionInput = document.getElementById("question-input");
const chatLog = document.getElementById("chat-log");
const useAgent = document.getElementById("use-agent");

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

async function refreshDocuments() {
  const res = await fetch("/api/documents");
  const data = await res.json();
  docList.innerHTML = "";
  for (const doc of data.documents) {
    docList.appendChild(el("li", null, `${doc.filename} — ${doc.chunk_count} chunks`));
  }
}

uploadBtn.addEventListener("click", async () => {
  const file = fileInput.files[0];
  if (!file) {
    uploadStatus.textContent = "Choose a file first.";
    return;
  }
  const formData = new FormData();
  formData.append("file", file);
  uploadStatus.textContent = "Uploading...";
  try {
    const res = await fetch("/api/documents", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed");
    uploadStatus.textContent = `Ingested "${data.filename}" into ${data.chunk_count} chunks.`;
    await refreshDocuments();
  } catch (err) {
    uploadStatus.textContent = `Error: ${err.message}`;
  }
});

function appendMessage(role, text, sources) {
  const msg = el("div", "msg");
  msg.appendChild(el("div", "role", role));
  msg.appendChild(el("div", null, text));
  if (sources && sources.length) {
    const src = el("div", "sources", "Sources: " + sources.map((s) => `${s.filename}#${s.chunk_index} (${s.score})`).join(", "));
    msg.appendChild(src);
  }
  chatLog.appendChild(msg);
  chatLog.scrollTop = chatLog.scrollHeight;
}

askBtn.addEventListener("click", async () => {
  const question = questionInput.value.trim();
  if (!question) return;
  appendMessage("You", question);
  questionInput.value = "";

  const endpoint = useAgent.checked ? "/api/agent/ask" : "/api/ask";
  try {
    const res = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Request failed");
    appendMessage("Assistant", data.answer, data.sources);
  } catch (err) {
    appendMessage("Assistant", `Error: ${err.message}`);
  }
});

questionInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") askBtn.click();
});

refreshDocuments();

"use strict";
const $ = selector => document.querySelector(selector);
const dialog = $("dialog");
const question = $("textarea");
let busy = false;
let configuredEmail = "";
let previousQuery = "";

function statusMessage(message, error = false) {
  const box = dialog.open ? $("#notice") : $("#status");
  box.textContent = message;
  box.classList.toggle("error", error);
}

async function api(path, data) {
  const options = {cache: "no-store", redirect: "error"};
  if (data !== undefined) {
    options.method = "POST";
    options.headers = {"Content-Type": "application/json"};
    options.body = JSON.stringify(data);
  }
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) {
    throw new Error(typeof result.detail === "string" ? result.detail : "Check the submitted details and try again.");
  }
  return result;
}

async function run(message, action) {
  if (busy) return;
  busy = true;
  const controls = document.querySelectorAll("button,input");
  controls.forEach(el => el.disabled = true);
  statusMessage(message);
  try {
    await action();
  } catch (error) {
    statusMessage(error instanceof TypeError || error instanceof SyntaxError
      ? "Could not reach the API. Check the server and try again." : error.message, true);
  } finally {
    busy = false;
    controls.forEach(el => el.disabled = false);
  }
}

async function health() {
  const data = await api("/health");
  $("#source").textContent = data.source === "gdrive" ? "Google Drive" : "Local documents";
  $("#docs").textContent = data.documents ?? data.docs;
  $("#chunks").textContent = data.chunks;
  return data;
}

function configure(data) {
  configuredEmail = data.service_account_email || "";
  $("#email").textContent = configuredEmail;
  $("#folder").value = data.folder_id || "";
  $("#keyHint").textContent = data.credential_configured
    ? "Leave blank to reuse the configured credentials."
    : "Choose a JSON key or leave blank to use server default credentials.";
  $("#models").textContent = "Embedding · " + data.models.embedding + "\nChat · " + data.models.chat;
  $("#settings").textContent = data.mode === "gdrive" ? "Manage connection" : "Set up Google Drive";
}

function clearChat() {
  $("#chat").replaceChildren();
  $("#intro").hidden = false;
  question.value = "";
  previousQuery = "";
  statusMessage("");
}

function add(parent, tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  parent.append(node);
  return node;
}

function showAnswer(query, data) {
  const chat = $("#chat");
  $("#intro").hidden = true;
  const prompt = add(chat, "p", query);
  prompt.className = "question";
  add(chat, "small", "Nimbus");
  add(chat, "p", data.answer);
  if (data.citations?.length) {
    add(chat, "small", "Sources");
    for (const item of data.citations) {
      const detail = add(chat, "details", "");
      add(detail, "summary", item.file_name + (item.page ? " · Page " + item.page : ""));
      add(detail, "p", item.quote);
      if (item.url?.startsWith("https://drive.google.com/file/d/")) {
        const link = add(detail, "a", "Open in Google Drive");
        link.href = item.url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
      }
    }
  } else if (data.sources?.length) {
    add(chat, "p", "Sources · " + data.sources.join(", "));
  }
  prompt.scrollIntoView({block: "start"});
}

$("#ask").onsubmit = event => {
  event.preventDefault();
  const query = question.value.trim();
  if (!query) return statusMessage("Enter a question.", true);
  run("Searching documents and checking sources…", async () => {
    const data = await api("/ask", {query, previous_query: previousQuery || null});
    showAnswer(query, data);
    previousQuery = data.resolved_query || query;
    if (question.value.trim() === query) question.value = "";
    statusMessage("");
    question.focus();
  });
};
question.onkeydown = event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("#ask").requestSubmit();
  }
};
$("#examples").onclick = event => {
  if (event.target.matches("button")) {
    question.value = event.target.textContent;
    question.focus();
  }
};
$("#clear").onclick = clearChat;
$("#sync").onclick = () => run("Syncing documents…", async () => {
  const result = await api("/sync-drive", {});
  const data = await health();
  const skipped = result.skipped?.length
    ? " " + result.skipped.length + " files skipped (" + [...new Set(result.skipped.map(item => item.reason))].join(", ") + ")."
    : "";
  statusMessage((data.chunks ? "Sync complete. Ask a question below." : "Sync complete. No searchable content found.") + skipped);
});

$("#settings").onclick = () => {
  dialog.showModal();
  run("Checking configuration…", async () => {
    configure(await api("/connection"));
    statusMessage("");
  });
};
$("#close").onclick = () => dialog.close();
dialog.oncancel = event => { if (busy) event.preventDefault(); };
dialog.onclose = () => {
  $("#key").value = "";
  $("#notice").textContent = "";
};

async function readKey() {
  const file = $("#key").files[0];
  if (!file) return;
  let key;
  try {
    key = JSON.parse(await file.text());
  } catch {
    throw new Error("Choose a valid Google service account JSON file.");
  }
  if (key?.type !== "service_account" || !key.client_email || !key.private_key) {
    throw new Error("Choose a service account key with a client email and private key.");
  }
  return key;
}
$("#key").onchange = () => run("", async () => {
  $("#email").textContent = "";
  $("#email").textContent = (await readKey())?.client_email || configuredEmail;
});

function connect(mode) {
  run(mode === "gdrive" ? "Testing folder access…" : "Switching source…", async () => {
    const body = {mode};
    if (mode === "gdrive") {
      body.folder_id = $("#folder").value.trim();
      if (!body.folder_id) throw new Error("Enter a folder URL or ID.");
      body.service_account = await readKey();
    }
    const data = await api("/connection", body);
    clearChat();
    configure(data);
    dialog.close();
    $("#docs").textContent = $("#chunks").textContent = "—";
    $("#source").textContent = data.mode === "gdrive" ? "Google Drive" : "Local documents";
    await health();
    statusMessage((mode === "gdrive" ? "Folder access verified." : "Local source selected.") + " Select Sync documents to update the index.");
  });
}
$("#connection").onsubmit = event => { event.preventDefault(); connect("gdrive"); };
$("#sample").onclick = () => connect("local");

run("Checking workspace…", async () => {
  const data = await health();
  configure(await api("/connection"));
  statusMessage(data.chunks ? "" : "Select Sync documents to index your files before asking a question.");
});

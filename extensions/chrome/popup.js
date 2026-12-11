async function cfg() {
  const saved = await chrome.storage.local.get(["apiUrl", "apiKey", "userId"]);
  return {
    apiUrl: (document.getElementById("apiUrl").value || saved.apiUrl || "http://127.0.0.1:8000").replace(/\/$/, ""),
    apiKey: document.getElementById("apiKey").value || saved.apiKey || "",
    userId: document.getElementById("userId").value || saved.userId || "me",
  };
}

async function saveCfg() {
  const c = await cfg();
  await chrome.storage.local.set(c);
  return c;
}

async function callApi(path, body) {
  const c = await saveCfg();
  const res = await fetch(`${c.apiUrl}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...(c.apiKey ? { Authorization: `Bearer ${c.apiKey}` } : {}) },
    body: JSON.stringify({ ...body, user_id: c.userId }),
  });
  return res.json();
}

document.addEventListener("DOMContentLoaded", async () => {
  const saved = await chrome.storage.local.get(["apiUrl", "apiKey", "userId"]);
  if (saved.apiUrl) document.getElementById("apiUrl").value = saved.apiUrl;
  if (saved.apiKey) document.getElementById("apiKey").value = saved.apiKey;
  if (saved.userId) document.getElementById("userId").value = saved.userId;

  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (tab?.id) {
    chrome.tabs.sendMessage(tab.id, { type: "GET_SELECTION" }, (resp) => {
      if (!chrome.runtime.lastError && resp?.text) {
        document.getElementById("text").value = resp.text;
      }
    });
  }

  document.getElementById("rememberBtn").addEventListener("click", async () => {
    const text = document.getElementById("text").value.trim();
    if (!text) return;
    const out = document.getElementById("out");
    out.textContent = "Saving...";
    try {
      const data = await callApi("/v1/memories", { text, source_type: "conversation", verification: "hypothesis", origin: tab?.url || "browser" });
      out.textContent = JSON.stringify(data, null, 2);
    } catch (e) {
      out.textContent = `Error: ${e.message}`;
    }
  });

  document.getElementById("recallBtn").addEventListener("click", async () => {
    const query = document.getElementById("text").value.trim();
    if (!query) return;
    const out = document.getElementById("out");
    out.textContent = "Recalling...";
    try {
      const data = await callApi("/v1/recall", { query });
      out.textContent = `${data.status} (${data.strategy})\n${data.answer}\n\nEvidence: ${(data.evidence || []).length} items`;
    } catch (e) {
      out.textContent = `Error: ${e.message}`;
    }
  });
});

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg?.type === "GET_SELECTION") {
    const selected = window.getSelection()?.toString()?.trim() || "";
    sendResponse({ text: selected.slice(0, 4000) });
  }
});

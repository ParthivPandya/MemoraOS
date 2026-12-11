# MemoraOS Chrome / Edge Extension

Local-first Manifest V3 extension connecting ChatGPT, Claude, Gemini, and Perplexity to your local `memoraos serve` instance (`http://127.0.0.1:8000`).

## Install (Developer Mode)
1. Start MemoraOS locally: `memoraos serve` (create an API key first with `memoraos keys create --tenant default --role write`).
2. Open `chrome://extensions` (or `edge://extensions`) and enable **Developer mode**.
3. Click **Load unpacked** and select `extensions/chrome/`.
4. Open the popup, enter your `MEMORAOS_API_KEY` and `user_id`, then select any text on ChatGPT/Claude/Gemini/Perplexity to save as a `hypothesis` memory or recall with evidence.

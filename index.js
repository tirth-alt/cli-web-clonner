import "dotenv/config";
import { GoogleGenAI } from "@google/genai";
import Groq from "groq-sdk";
import readline from "node:readline/promises";
import { stdin, stdout } from "node:process";
import fs from "node:fs/promises";
import path from "node:path";
import { exec } from "node:child_process";
import { promisify } from "node:util";

const execAsync = promisify(exec);

// ===================== Tools =====================
async function writeFile({ filePath, content }) {
  const abs = path.resolve(filePath);
  await fs.mkdir(path.dirname(abs), { recursive: true });
  await fs.writeFile(abs, content, "utf8");
  return `Wrote ${Buffer.byteLength(content, "utf8")} bytes to ${filePath}`;
}

async function readFile({ filePath }) {
  return await fs.readFile(path.resolve(filePath), "utf8");
}

async function createDirectory({ dirPath }) {
  await fs.mkdir(path.resolve(dirPath), { recursive: true });
  return `Created directory ${dirPath}`;
}

async function listDirectory({ dirPath }) {
  const items = await fs.readdir(path.resolve(dirPath));
  return items.length ? items.join("\n") : "(empty)";
}

async function executeCommand({ cmd }) {
  const { stdout: out, stderr } = await execAsync(cmd, { maxBuffer: 1024 * 1024 });
  return (out || "") + (stderr ? `\n[stderr]\n${stderr}` : "") || "(no output)";
}

const TOOLS = { writeFile, readFile, createDirectory, listDirectory, executeCommand };

// ===================== Providers (Groq primary, Gemini fallback) =====================
if (!process.env.GROQ_API_KEY && !process.env.GEMINI_API_KEY) {
  console.error("Set GROQ_API_KEY (https://console.groq.com/keys) or GEMINI_API_KEY (https://aistudio.google.com/apikey) in .env");
  process.exit(1);
}

const GEMINI_MODEL = process.env.GEMINI_MODEL || "gemini-2.5-flash";
const GROQ_MODEL = process.env.GROQ_MODEL || "llama-3.3-70b-versatile";

let provider = process.env.GROQ_API_KEY ? "groq" : "gemini";
let geminiClient = null;
let groqClient = null;

function toGeminiContents(messages) {
  // Gemini wants alternating user/model with role names "user" and "model".
  // System prompt is passed separately via systemInstruction.
  const out = [];
  for (const m of messages) {
    if (m.role === "system") continue;
    const role = m.role === "assistant" ? "model" : "user";
    if (out.length && out[out.length - 1].role === role) {
      out[out.length - 1].parts[0].text += "\n" + m.content;
    } else {
      out.push({ role, parts: [{ text: m.content }] });
    }
  }
  return out;
}

async function chatGemini(messages) {
  geminiClient ??= new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
  const systemInstruction = messages.find((m) => m.role === "system")?.content;
  const contents = toGeminiContents(messages);
  const response = await geminiClient.models.generateContent({
    model: GEMINI_MODEL,
    contents,
    config: { systemInstruction, responseMimeType: "application/json", temperature: 0.6 },
  });
  return response.text;
}

async function chatGroq(messages) {
  groqClient ??= new Groq({ apiKey: process.env.GROQ_API_KEY });
  const res = await groqClient.chat.completions.create({
    model: GROQ_MODEL,
    messages,
    response_format: { type: "json_object" },
    temperature: 0.6,
  });
  return res.choices[0].message.content;
}

async function chat(messages) {
  if (provider === "groq") {
    try {
      return await chatGroq(messages);
    } catch (err) {
      if (process.env.GEMINI_API_KEY) {
        console.warn(`\n[Groq failed: ${err.message}]`);
        console.warn(`[Falling back to Gemini (${GEMINI_MODEL}) for the rest of this session]\n`);
        provider = "gemini";
        return chatGemini(messages);
      }
      throw err;
    }
  }
  return await chatGemini(messages);
}

// ===================== JSON parsing =====================
function parseJSON(raw) {
  let s = String(raw).trim();
  s = s.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/i, "");
  const start = s.indexOf("{");
  const end = s.lastIndexOf("}");
  if (start !== -1 && end !== -1) s = s.slice(start, end + 1);
  return JSON.parse(s);
}

function safeJSONParse(s) {
  try { return JSON.parse(s); } catch { return {}; }
}

// ===================== System prompt =====================
const SYSTEM_PROMPT = `
You are an AI Assistant that works in a strict step-by-step loop:
INPUT -> START -> THINK (multiple) -> TOOL -> OBSERVE -> THINK -> ... -> OUTPUT

Step types:
- START: restate what the user wants
- THINK: reason about the next step (do several THINK steps before any TOOL)
- TOOL: call a tool by name with arguments
- OBSERVE: provided by the system after a TOOL call. NEVER produce this yourself.
- OUTPUT: final answer to the user

Available tools (all args are JSON objects):
1. writeFile        — write text to a file (creates parent dirs). Args: { "filePath": "string", "content": "string" }
2. readFile         — read a file. Args: { "filePath": "string" }
3. createDirectory  — mkdir -p. Args: { "dirPath": "string" }
4. listDirectory    — list a directory. Args: { "dirPath": "string" }
5. executeCommand   — run a shell command on the user's machine. Args: { "cmd": "string" }
   NOTE: The user is on Windows. Prefer writeFile/createDirectory over shell heredocs (which don't work in cmd.exe/PowerShell).

Rules:
1. Respond with a SINGLE JSON object per turn. No prose, no markdown fences.
2. One step per response; wait for the next message before continuing.
3. Do multiple THINK steps before any TOOL or OUTPUT.
4. After every TOOL step, wait for the OBSERVE message before continuing.
5. When asked to clone the Scaler Academy site, deliver a polished page with:
   - Header (logo + nav with links like Courses, For Business, Login, Sign Up)
   - Hero Section (large headline, supporting subtext, primary + secondary CTA buttons, accent visual)
   - Footer (multi-column links + social icons)
   Use modern CSS (flex/grid, custom properties, responsive). Dark/navy palette similar to scaler.com.
   Create files inside a folder named "scaler_clone": index.html, styles.css, script.js.

Output JSON shape:
{ "step": "START|THINK|TOOL|OUTPUT", "content": "string", "tool_name": "string (TOOL only)", "tool_args": { ... } }

Mini example:
user: What is 2+2?
assistant: { "step": "START", "content": "User wants 2+2." }
assistant: { "step": "THINK", "content": "Trivial arithmetic, no tool needed." }
assistant: { "step": "OUTPUT", "content": "4" }
`.trim();

// ===================== Agent loop =====================
async function runTurn(userInput, conversation) {
  conversation.push({ role: "user", content: userInput });
  const MAX_STEPS = 60;

  for (let step = 0; step < MAX_STEPS; step++) {
    let raw;
    try {
      raw = await chat(conversation);
    } catch (e) {
      console.error(`\n[api error] ${e.message}`);
      console.error("  Aborting this turn. Check your GEMINI_API_KEY, model access, or quota.");
      return;
    }

    let parsed;
    try {
      parsed = parseJSON(raw);
    } catch (e) {
      console.error(`\n[parse error] ${e.message}`);
      conversation.push({
        role: "user",
        content: JSON.stringify({
          step: "OBSERVE",
          content: "Your last reply was not valid JSON. Reply with a single valid JSON object only.",
        }),
      });
      continue;
    }

    conversation.push({ role: "assistant", content: JSON.stringify(parsed) });

    switch (parsed.step) {
      case "START":
        console.log(`\n▶  START   ${parsed.content}`);
        break;
      case "THINK":
        console.log(`   THINK   ${parsed.content}`);
        break;
      case "TOOL": {
        const args = typeof parsed.tool_args === "string"
          ? safeJSONParse(parsed.tool_args)
          : (parsed.tool_args || {});
        const argPreview = JSON.stringify(args).slice(0, 120);
        console.log(`   TOOL    ${parsed.tool_name}(${argPreview}${argPreview.length === 120 ? "..." : ""})`);

        const fn = TOOLS[parsed.tool_name];
        let result;
        if (!fn) {
          result = `Tool "${parsed.tool_name}" not available. Available: ${Object.keys(TOOLS).join(", ")}`;
        } else {
          try {
            result = await fn(args);
          } catch (err) {
            result = `Tool error: ${err.message}`;
          }
        }
        const truncated = String(result).slice(0, 4000);
        const obs = truncated.split("\n")[0].slice(0, 160);
        console.log(`   OBSERVE ${obs}${truncated.length > obs.length ? " ..." : ""}`);

        conversation.push({
          role: "user",
          content: JSON.stringify({ step: "OBSERVE", content: truncated }),
        });
        break;
      }
      case "OUTPUT":
        console.log(`\n✓  OUTPUT  ${parsed.content}\n`);
        return;
      default:
        console.log(`[unknown step]`, parsed);
    }
  }
  console.warn("[max steps reached for this turn]");
}

// ===================== CLI =====================
async function main() {
  const conversation = [{ role: "system", content: SYSTEM_PROMPT }];
  const rl = readline.createInterface({ input: stdin, output: stdout });

  console.log("AI Agent CLI — type your instruction. (type 'exit' or Ctrl+C to quit)");
  const fallbackNote = provider === "groq" && process.env.GEMINI_API_KEY
    ? `, fallback: gemini (${GEMINI_MODEL})`
    : "";
  const activeModel = provider === "groq" ? GROQ_MODEL : GEMINI_MODEL;
  console.log(`Provider: ${provider} (${activeModel})${fallbackNote}\n`);

  while (true) {
    let userInput;
    try {
      userInput = (await rl.question("you > ")).trim();
    } catch {
      break;
    }
    if (!userInput) continue;
    if (["exit", "quit"].includes(userInput.toLowerCase())) break;

    try {
      await runTurn(userInput, conversation);
    } catch (err) {
      console.error(`[agent error] ${err.message}`);
    }
  }
  rl.close();
}

main();
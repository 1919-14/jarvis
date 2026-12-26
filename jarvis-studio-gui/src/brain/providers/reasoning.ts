/**
 * Reasoning ("thinking") model helpers — port of the desktop backend's
 * `llm/reasoning.py` (its tests run here too).
 *
 * Reasoning models expose their chain of thought in different ways:
 *  - OpenAI-compatible servers (DeepSeek, TokenRouter, OpenRouter, …) return it in
 *    `delta.reasoning_content` / `message.reasoning_content` (or `reasoning`).
 *  - Some models/proxies embed it inline in the content inside think tags
 *    (`<think>…</think>` / `<thinking>…</thinking>`), even split across chunks.
 *
 * JARVIS keeps reasoning separate from the spoken/displayed answer: it is shown in a
 * collapsible panel in the chat and is never sent to TTS or fed back as history.
 */

const START_RE = /<(think|thinking)>/i;
const TAG_PREFIXES = ["<think>", "<thinking>"];

/** Reasoning text carried by one OpenAI-compatible streaming delta or message. */
export function deltaReasoning(delta: unknown): string {
  if (!delta || typeof delta !== "object") return "";
  const d = delta as Record<string, unknown>;
  let out = "";
  for (const key of ["reasoning_content", "reasoning"]) {
    const val = d[key];
    if (typeof val === "string" && val) out += val;
    else if (Array.isArray(val)) {
      for (const item of val) {
        if (item && typeof item === "object") {
          const o = item as Record<string, unknown>;
          out += String(o.text ?? o.summary ?? "");
        } else if (typeof item === "string") out += item;
      }
    }
  }
  const details = d.reasoning_details;
  if (Array.isArray(details)) {
    for (const item of details) {
      if (item && typeof item === "object") {
        const o = item as Record<string, unknown>;
        out += String(o.text ?? o.summary ?? "");
      }
    }
  }
  return out;
}

/** Length of the longest suffix of `buf` that is a proper prefix of any candidate. */
function partialSuffixLen(buf: string, candidates: string[]): number {
  const low = buf.toLowerCase();
  let best = 0;
  for (const cand of candidates) {
    const c = cand.toLowerCase();
    const maxK = Math.min(low.length, c.length - 1);
    for (let k = maxK; k > 0; k--) {
      if (low.endsWith(c.slice(0, k))) {
        best = Math.max(best, k);
        break;
      }
    }
  }
  return best;
}

/**
 * Split inline think-tag reasoning out of streamed content, even when tags are split
 * across chunks. `feed(delta) -> [thinkingDelta, contentDelta]`,
 * `flush() -> [thinkingTail, contentTail]`.
 */
export class ThinkTagFilter {
  private buf = "";
  private mode: "content" | "think" = "content";
  private tag = "think";
  private emittedContent = false;

  feed(delta: string): [string, string] {
    if (!delta) return ["", ""];
    this.buf += delta;
    let thinking = "";
    let content = "";
    while (this.buf) {
      if (this.mode === "content") {
        const m = START_RE.exec(this.buf);
        if (m) {
          const before = this.buf.slice(0, m.index);
          if (before) {
            content += before;
            this.emittedContent = true;
          }
          this.mode = "think";
          this.tag = m[1]!.toLowerCase();
          this.buf = this.buf.slice(m.index + m[0].length);
          continue;
        }
        // Hold leading whitespace until we know whether a tag follows.
        if (!this.emittedContent && !this.buf.trim()) break;
        const hold = partialSuffixLen(this.buf, TAG_PREFIXES);
        if (hold) {
          const cut = this.buf.length - hold;
          if (cut > 0) {
            content += this.buf.slice(0, cut);
            this.emittedContent = true;
            this.buf = this.buf.slice(cut);
          }
        } else {
          content += this.buf;
          this.emittedContent = true;
          this.buf = "";
        }
        break;
      } else {
        const closers = this.tag === "think" ? ["</think>", "</thinking>"] : [`</${this.tag}>`];
        let hit: { idx: number; len: number } | undefined;
        const low = this.buf.toLowerCase();
        for (const closer of closers) {
          const idx = low.indexOf(closer.toLowerCase());
          if (idx >= 0 && (!hit || idx < hit.idx)) hit = { idx, len: closer.length };
        }
        if (hit) {
          thinking += this.buf.slice(0, hit.idx);
          this.buf = this.buf.slice(hit.idx + hit.len);
          this.mode = "content";
          this.emittedContent = true; // a later tag is just text
          continue;
        }
        const hold = partialSuffixLen(this.buf, closers);
        if (hold) {
          const cut = this.buf.length - hold;
          if (cut > 0) {
            thinking += this.buf.slice(0, cut);
            this.buf = this.buf.slice(cut);
          }
        } else {
          thinking += this.buf;
          this.buf = "";
        }
        break;
      }
    }
    return [thinking, content];
  }

  flush(): [string, string] {
    if (!this.buf) return ["", ""];
    const rest = this.buf;
    this.buf = "";
    if (this.mode === "think") {
      this.mode = "content";
      return [rest, ""];
    }
    return ["", rest];
  }
}

/** Return `[thinking, answer]` from a complete (non-streamed) text. */
export function splitInlineThinking(text: string): [string, string] {
  if (!text) return ["", ""];
  const f = new ThinkTagFilter();
  const [t1, c1] = f.feed(text);
  const [t2, c2] = f.flush();
  return [t1 + t2, c1 + c2];
}

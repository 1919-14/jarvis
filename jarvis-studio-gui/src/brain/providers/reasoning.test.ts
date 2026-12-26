import { describe, it, expect } from "vitest";
import { ThinkTagFilter, deltaReasoning, splitInlineThinking } from "./reasoning";

const O = "<";
const C = ">";
const OPEN = `${O}think${C}`;
const CLOSE = `${O}/think${C}`;
const OPENING = `${O}thinking${C}`;

describe("ThinkTagFilter", () => {
  it("passes plain content straight through", () => {
    const f = new ThinkTagFilter();
    expect(f.feed("Hello")).toEqual(["", "Hello"]);
    expect(f.feed(" world")).toEqual(["", " world"]);
    expect(f.flush()).toEqual(["", ""]);
  });

  it("splits an inline think block even across chunks", () => {
    const f = new ThinkTagFilter();
    const out = [
      f.feed("Let me "),
      f.feed(`${O}thi`),
      f.feed(`nk${C}Aha, `),
      f.feed(`done${CLOSE}The answer.`),
      f.flush(),
    ];
    expect(out.map(([t]) => t).join("")).toBe("Aha, done");
    expect(out.map(([, c]) => c).join("")).toBe("Let me The answer.");
  });

  it("supports the thinking tag spelling and split closing tags", () => {
    const f = new ThinkTagFilter();
    const out = [
      f.feed(`${OPENING}plan`),
      f.feed(`</think`),
      f.feed(`ing>Answer`),
      f.flush(),
    ];
    expect(out.map(([t]) => t).join("")).toBe("plan");
    expect(out.map(([, c]) => c).join("")).toBe("Answer");
  });

  it("returns an unclosed think tail as reasoning on flush", () => {
    const f = new ThinkTagFilter();
    expect(f.feed(`${OPEN}still thinking`)).toEqual(["still thinking", ""]);
    expect(f.flush()).toEqual(["", ""]);
  });
});

describe("deltaReasoning", () => {
  it("reads reasoning_content, reasoning, lists and reasoning_details", () => {
    expect(deltaReasoning({ reasoning_content: "a" })).toBe("a");
    expect(deltaReasoning({ reasoning: "b" })).toBe("b");
    expect(deltaReasoning({ reasoning: [{ text: "c" }, { summary: "d" }, "e"] })).toBe("cde");
    expect(deltaReasoning({ reasoning_details: [{ text: "f" }, { summary: "g" }] })).toBe("fg");
    expect(deltaReasoning({ content: "answer" })).toBe("");
    expect(deltaReasoning(null)).toBe("");
  });
});

describe("splitInlineThinking", () => {
  it("returns thinking and answer from a complete text", () => {
    expect(splitInlineThinking(`${OPEN}why${CLOSE}Because.`)).toEqual(["why", "Because."]);
    expect(splitInlineThinking("Just the answer")).toEqual(["", "Just the answer"]);
    expect(splitInlineThinking("")).toEqual(["", ""]);
  });
});

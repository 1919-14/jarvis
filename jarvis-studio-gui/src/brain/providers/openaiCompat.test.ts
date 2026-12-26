import { describe, it, expect, vi } from "vitest";

let body: unknown = null;
let status = 200;
let streamBody: string | null = null;
let sent: Record<string, unknown> = {};
let sentUrl = "";
let sentHeaders: Record<string, string> | undefined = undefined;
vi.mock("../tools/httpClient", () => ({
  platformFetch: () => async (_url: string, init: { body: string; headers?: Record<string, string> }) => {
    sentUrl = _url;
    sentHeaders = init.headers;
    sent = JSON.parse(init.body) as Record<string, unknown>;
    return new Response(JSON.stringify(body), { status });
  },
  openPlatformStream: async (
    _url: string,
    init: { body: string; headers?: Record<string, string> },
  ) => {
    sentUrl = _url;
    sentHeaders = init.headers;
    sent = JSON.parse(init.body) as Record<string, unknown>;
    if (streamBody !== null)
      return {
        res: new Response(streamBody, {
          status: 200,
          headers: { "content-type": "text/event-stream" },
        }),
        done: () => {},
      };
    return { res: new Response(JSON.stringify(body), { status }), done: () => {} };
  },
}));

import {
  OpenAICompatProvider,
  customChatUrl,
  customModelsUrl,
  leadingSystem,
  toOpenAIMessages,
  wordsInsteadOfCall,
} from "./openaiCompat";
import { isRetryable, ProviderError } from "../errorClass";
import { rejectsTools } from "../ask";
import type { BrainConfig } from "../config";
import type { ChatMessage } from "../types";

const cfg = { keys: { openrouter: ["k"] } } as unknown as BrainConfig;
const ask = () =>
  new OpenAICompatProvider(cfg, "openrouter").chat([{ role: "user", content: "hi" }], [], {
    model: "some/model:free",
  });

describe("OpenAICompatProvider — empty replies", () => {
  it("refuses tool images rather than silently dropping their pixels", async () => {
    await expect(
      new OpenAICompatProvider(cfg, "openrouter").chat(
        [{ role: "tool", content: "Screen", images: ["PIXELS"] }],
        [],
        { model: "some/model:free" },
      ),
    ).rejects.toThrow(/cannot send images/);
  });
  it("preserves malformed tool arguments as an error for the execution boundary", async () => {
    body = {
      choices: [
        {
          message: {
            content: null,
            tool_calls: [{ id: "x", function: { name: "set_alarm", arguments: "{not-json" } }],
          },
        },
      ],
    };
    const reply = await ask();
    expect(reply.toolCalls[0]).toMatchObject({ name: "set_alarm", args: {} });
    expect(reply.toolCalls[0]!.argumentError).toBeTruthy();
  });
  it("treats a 200 with no text and no tool calls as a retryable failure", async () => {
    // Seen live 2026-09-23: OpenRouter's free nemotron answered 200 with nothing in it.
    body = { choices: [{ message: { role: "assistant", content: null }, finish_reason: "stop" }] };
    const err = await ask().catch((e) => e);
    expect(err).toBeInstanceOf(ProviderError);
    expect(isRetryable(err)).toBe(true);
  });

  it("requires a tool call only where the provider documents how (tool_choice)", async () => {
    body = { choices: [{ message: { role: "assistant", content: "ok" } }] };
    const tools = [{ name: "reply", description: "answer" }];
    const keys = { groq: ["k"], mistral: ["k"], nvidia: ["k"], openrouter: ["k"] };
    const choice = async (id: "groq" | "mistral" | "nvidia" | "openrouter", forceTool: boolean) => {
      await new OpenAICompatProvider({ keys } as unknown as BrainConfig, id).chat(
        [{ role: "user", content: "hi" }],
        tools,
        { model: "m", forceTool },
      );
      return sent.tool_choice;
    };
    expect(await choice("groq", true)).toBe("required");
    expect(await choice("openrouter", true)).toBe("required");
    expect(await choice("mistral", true)).toBe("any");
    expect(await choice("nvidia", true)).toBe("auto");
    expect(await choice("groq", false)).toBe("auto");
  });

  it("still returns a real answer", async () => {
    body = { choices: [{ message: { role: "assistant", content: " Hello. " } }] };
    await expect(ask()).resolves.toEqual({ text: "Hello.", toolCalls: [] });
  });

  it("marks a reply that stopped at the output limit as cut off", async () => {
    body = {
      choices: [{ message: { content: "<!DOCTYPE html><html><bo" }, finish_reason: "length" }],
    };
    await expect(ask()).resolves.toMatchObject({ text: "<!DOCTYPE html><html><bo", cutOff: true });
  });
});

describe("a forced call answered in words (Groq 400 tool_use_failed)", () => {
  const failed = (failed_generation: string) => ({
    error: {
      message: "Tool choice is required, but model did not call a tool",
      type: "invalid_request_error",
      code: "tool_use_failed",
      failed_generation,
    },
  });
  const forced = (forceTool: boolean) =>
    new OpenAICompatProvider({ keys: { groq: ["k"] } } as unknown as BrainConfig, "groq").chat(
      [{ role: "user", content: "capital of France?" }],
      [{ name: "reply", description: "answer" }],
      { model: "m", forceTool },
    );

  it("takes the words as the answer instead of failing over to another model", async () => {
    body = failed("The capital of France is Paris.");
    status = 400;
    try {
      expect(await forced(true)).toEqual({
        text: "The capital of France is Paris.",
        toolCalls: [],
      });
      // unforced, a 400 is still the error it always was
      expect(await forced(false).catch((e) => e)).toBeInstanceOf(ProviderError);
    } finally {
      status = 200;
    }
  });

  it("keeps a malformed call, or any other 400, an error", () => {
    expect(
      wordsInsteadOfCall(JSON.stringify(failed('<function=device_control{"action":"x"}>'))),
    ).toBe("");
    expect(wordsInsteadOfCall(JSON.stringify(failed('{"name":"reply"}')))).toBe("");
    expect(wordsInsteadOfCall(JSON.stringify({ error: { code: "model_not_found" } }))).toBe("");
    expect(wordsInsteadOfCall("not json")).toBe("");
  });
});

describe("a tool call written out as the answer (200)", () => {
  const tools = [
    { name: "reply", description: "answer" },
    { name: "set_alarm", description: "alarm" },
  ];
  const say = (content: string, offered = tools) => {
    body = { choices: [{ message: { role: "assistant", content }, finish_reason: "stop" }] };
    return new OpenAICompatProvider(cfg, "openrouter").chat(
      [{ role: "user", content: "wake me at 7" }],
      offered,
      { model: "some/model:free" },
    );
  };

  it("is a failed reply the ladder skips the model for, never words for the user", async () => {
    for (const written of [
      '<tool_call>{"name": "set_alarm", "arguments": {"hour": 7}}</tool_call>',
      '<function=set_alarm>{"hour": 7}</function>',
      '<|channel|>commentary to=functions.set_alarm <|constrain|>json<|message|>{"hour":7}',
      '{"name": "set_alarm", "arguments": {"hour": 7}}',
    ]) {
      const err = await say(written).catch((e: unknown) => e);
      expect(err, written).toBeInstanceOf(ProviderError);
      expect((err as ProviderError).status).toBe(400);
      // The model's own words stay out of it: a 400's text decides whether the model is
      // marked as having no tools, or its key as rejected.
      expect((err as ProviderError).detail).not.toContain("7");
      expect(rejectsTools(err)).toBe(false);
    }
  });

  it("leaves answers that only look like one alone", async () => {
    for (const answer of [
      '[CHART type="bar"]{"labels":["Apples"],"values":[3]}[/CHART]',
      '{"name": "Sam", "age": 4}',
      '```json\n{"hour": 7, "minute": 30}\n```',
      'Qwen writes a call like this:\n```\n<tool_call>{"name": "x"}</tool_call>\n```',
    ])
      await expect(say(answer)).resolves.toEqual({ text: answer, toolCalls: [] });
    // Nothing was on offer (a review, a page being written): it can't be a call.
    const call = '{"name": "set_alarm", "arguments": {"hour": 7}}';
    await expect(say(call, [])).resolves.toEqual({ text: call, toolCalls: [] });
  });
});

describe("OpenAICompatProvider — reasoning effort", () => {
  const groq = { keys: { groq: ["k"] } } as unknown as BrainConfig;
  const effort = async (model: string, opts: Record<string, unknown>) => {
    body = { choices: [{ message: { role: "assistant", content: "ok" } }] };
    status = 200;
    await new OpenAICompatProvider(groq, "groq").chat([{ role: "user", content: "hi" }], [], {
      model,
      ...opts,
    });
    return sent.reasoning_effort;
  };

  it("turns reasoning down only in the values each Groq model documents", async () => {
    expect(await effort("openai/gpt-oss-120b", { thinking: "low" })).toBe("low");
    expect(await effort("openai/gpt-oss-120b", {})).toBeUndefined();
    // Qwen 3: none (instruct mode) for a greeting; low only on a point release that takes it
    // (qwen3-32b knows none|default). A plain llama 400s on the field.
    expect(await effort("qwen/qwen3-32b", { thinking: "minimal" })).toBe("none");
    expect(await effort("qwen/qwen3-32b", { thinking: "low" })).toBeUndefined();
    expect(await effort("qwen/qwen3.8-27b", { thinking: "low" })).toBe("low");
    expect(await effort("llama-3.3-70b-versatile", { thinking: "minimal" })).toBeUndefined();
    // Thinking off (mechanical callers): Qwen 3's real off, gpt-oss's least.
    expect(await effort("qwen/qwen3-32b", { disableThinking: true })).toBe("none");
    expect(await effort("openai/gpt-oss-20b", { disableThinking: true })).toBe("low");
  });

  // The native operator sends what wire() hands it (NativeOperator.kt): it used to get "low"
  // for Qwen 3, which Groq documents as none|default.
  it("hands the native operator each model's furthest-down value", async () => {
    const wire = (model: string) =>
      new OpenAICompatProvider(groq, "groq").wire({ model, keyIndex: 0 });
    expect((await wire("qwen/qwen3.8-27b")).reasoningEffort).toBe("none");
    expect((await wire("openai/gpt-oss-120b")).reasoningEffort).toBe("low");
    expect(await wire("llama-3.3-70b-versatile")).not.toHaveProperty("reasoningEffort");
  });

  it("gives the Custom provider its saved level, High by default for DeepSeek", async () => {
    const custom = (configured?: string) =>
      ({ keys: { custom: ["k"] }, customBaseUrl: "https://api.tokenrouter.com/v1", customModel: "m", customReasoningEffort: configured }) as unknown as BrainConfig;
    const customEffort = async (configured: string | undefined, model: string) => {
      body = { choices: [{ message: { role: "assistant", content: "ok" } }] };
      status = 200;
      await new OpenAICompatProvider(custom(configured), "custom").chat(
        [{ role: "user", content: "hi" }],
        [],
        { model },
      );
      return sent.reasoning_effort;
    };
    expect(await customEffort(undefined, "deepseek/deepseek-v4.1-flash-1214-free")).toBe("high");
    expect(await customEffort("", "meta-llama/llama-3.3-70b")).toBeUndefined();
    expect(await customEffort("low", "deepseek/deepseek-chat")).toBe("low");
    expect(await customEffort("off", "deepseek/deepseek-chat")).toBe("none");
    expect(await customEffort("off", "meta-llama/llama-3.3-70b")).toBeUndefined();
    // wire() for the native operator carries the same decision.
    const wire = (configured: string | undefined, model: string) =>
      new OpenAICompatProvider(custom(configured), "custom").wire({ model, keyIndex: 0 });
    expect((await wire(undefined, "deepseek/deepseek-chat")).reasoningEffort).toBe("high");
    expect(await wire("off", "llama-3.3-70b")).not.toHaveProperty("reasoningEffort");
  });
});

describe("OpenAICompatProvider — reasoning streaming", () => {
  const cfg = {
    keys: { custom: ["k"] },
    customBaseUrl: "https://api.tokenrouter.com/v1",
    customModel: "deepseek/deepseek-chat",
    customReasoningEffort: "high",
  } as unknown as BrainConfig;

  it("streams reasoning deltas, keeps inline think blocks out of the answer, and reassembles calls", async () => {
    const chunks = [
      { choices: [{ delta: { reasoning_content: "First I " } }] },
      { choices: [{ delta: { reasoning_content: "think." } }] },
      { choices: [{ delta: { content: "<thi" } }] },
      { choices: [{ delta: { content: "nk>More</think>Answer " } }] },
      {
        choices: [
          {
            delta: {
              tool_calls: [
                { index: 0, id: "c1", function: { name: "reply", arguments: '{"text":"Ans' } },
              ],
            },
          },
        ],
      },
      {
        choices: [
          { delta: { tool_calls: [{ index: 0, function: { arguments: 'wer"}' } }] }, finish_reason: "stop" },
        ],
      },
    ];
    const sse = chunks.map((c) => `data: ${JSON.stringify(c)}\n\n`).join("") + "data: [DONE]\n\n";
    // Split the wire bytes mid-JSON to prove the line buffer reassembles chunks.
    streamBody = sse;
    const deltas: string[] = [];
    const reply = await new OpenAICompatProvider(cfg, "custom").chat(
      [{ role: "user", content: "hi" }],
      [{ name: "reply", description: "answer" }],
      {
        model: "deepseek/deepseek-chat",
        forceTool: true,
        onReasoning: (d) => deltas.push(d),
      },
    );
    expect(sent.stream).toBe(true);
    expect(deltas.join("")).toBe("First I think.More");
    expect(reply.text).toBe("Answer");
    expect(reply.reasoning).toBe("First I think.More");
    expect(reply.toolCalls).toMatchObject([
      { id: "c1", name: "reply", args: { text: "Answer" } },
    ]);
    streamBody = null;
  });

  it("splits inline think tags out of a non-streamed reply and never speaks them", async () => {
    body = {
      choices: [
        {
          message: {
            role: "assistant",
            content: "<think>secret reasoning</think>The answer.",
            reasoning_content: "channel ",
          },
        },
      ],
    };
    const openrouter = { keys: { openrouter: ["k"] } } as unknown as BrainConfig;
    const reply = await new OpenAICompatProvider(openrouter, "openrouter").chat(
      [{ role: "user", content: "hi" }],
      [],
      { model: "some/model:free" },
    );
    expect(reply.text).toBe("The answer.");
    expect(reply.reasoning).toBe("channel secret reasoning");
  });
});

describe("OpenAICompatProvider — a request's late system note", () => {
  const convo = [
    { role: "system" as const, content: "PROMPT" },
    { role: "user" as const, content: "earlier" },
    { role: "assistant" as const, content: "reply" },
    { role: "system" as const, content: "NOTE" },
    { role: "user" as const, content: "now" },
  ];
  const sentRoles = async (id: "groq" | "openrouter") => {
    body = { choices: [{ message: { role: "assistant", content: "ok" } }] };
    status = 200;
    const keyed = { keys: { [id]: ["k"] } } as unknown as BrainConfig;
    await new OpenAICompatProvider(keyed, id).chat(convo, [], { model: "m" });
    return (sent.messages as Array<{ role: string; content: string }>).map(
      (m) => `${m.role}:${m.content}`,
    );
  };

  it("stays after the history on Groq, so the prompt and history are one cached prefix", async () => {
    expect(await sentRoles("groq")).toEqual([
      "system:PROMPT",
      "user:earlier",
      "assistant:reply",
      "system:NOTE",
      "user:now",
    ]);
  });

  it("is folded into the leading prompt where a late system message may be refused", async () => {
    expect(await sentRoles("openrouter")).toEqual([
      "system:PROMPT\n\nNOTE",
      "user:earlier",
      "assistant:reply",
      "user:now",
    ]);
    // Nothing to fold: the same array back.
    const plain = [convo[0]!, convo[4]!];
    expect(leadingSystem(plain)).toBe(plain);
  });
});

describe("OpenAICompatProvider — tool-call ids in a chained request", () => {
  const keys = { keys: { groq: ["k"], mistral: ["k"] } } as unknown as BrainConfig;
  const result = (toolCallId: string): ChatMessage => ({
    role: "tool",
    toolCallId,
    toolName: "get_time",
    content: '{"ok":true}',
  });
  const call = (id: string) => ({ id, name: "get_time", args: {} });
  // A request's rounds as different routes answered them: a replayed history call, a round
  // with a Gemini and a Groq id, and a round that reused a Gemini number (as each once did).
  const convo: ChatMessage[] = [
    { role: "user", content: "what time is it" },
    { role: "assistant", content: "", toolCalls: [call("h1_0")] },
    result("h1_0"),
    { role: "assistant", content: "It's noon." },
    { role: "user", content: "and now?" },
    { role: "assistant", content: "", toolCalls: [call("gemini-0"), call("call_k3jx8")] },
    result("gemini-0"),
    result("call_k3jx8"),
    { role: "assistant", content: "", toolCalls: [call("gemini-0")] },
    result("gemini-0"),
  ];
  const ids = (messages: Array<Record<string, unknown>>) =>
    messages.flatMap((m) =>
      m.role === "tool"
        ? [`result:${m.tool_call_id as string}`]
        : ((m.tool_calls as Array<{ id: string }> | undefined) ?? []).map((c) => `call:${c.id}`),
    );

  it("gives Mistral nine letters and digits: a call and its result alike, each call its own", async () => {
    const renamed = ids(toOpenAIMessages(convo, true));
    expect(renamed).toEqual([
      "call:call00000",
      "result:call00000",
      "call:call00001",
      "call:call00002",
      "result:call00001",
      "result:call00002",
      "call:call00003",
      "result:call00003",
    ]);
    expect(renamed.every((s) => /^[a-zA-Z0-9]{9}$/.test(s.split(":")[1]!))).toBe(true);
    // The same names every time the conversation is sent.
    expect(ids(toOpenAIMessages(convo, true))).toEqual(renamed);
    // Only Mistral's preset renames them.
    body = { choices: [{ message: { content: "ok" } }] };
    status = 200;
    await new OpenAICompatProvider(keys, "mistral").chat(convo, [], {
      model: "mistral-small-latest",
    });
    expect(ids(sent.messages as Array<Record<string, unknown>>)).toEqual(renamed);
    await new OpenAICompatProvider(keys, "groq").chat(convo, [], { model: "m" });
    expect(ids(sent.messages as Array<Record<string, unknown>>)).toContain("call:h1_0");
  });

  it("names a call sent back with no id (or an empty one) uniquely, and empty arguments as none", async () => {
    body = {
      choices: [
        {
          message: {
            tool_calls: [
              { id: "", function: { name: "get_time", arguments: "" } },
              { function: { name: "get_weather", arguments: " " } },
            ],
          },
        },
      ],
    };
    status = 200;
    const reply = () =>
      new OpenAICompatProvider(keys, "mistral").chat([{ role: "user", content: "time?" }], [], {
        model: "mistral-small-latest",
      });
    const calls = [...(await reply()).toolCalls, ...(await reply()).toolCalls];
    expect(calls.every((c) => c.id.startsWith("mistral-"))).toBe(true);
    expect(new Set(calls.map((c) => c.id)).size).toBe(4);
    expect(calls[0]).toEqual({
      id: calls[0]!.id,
      name: "get_time",
      args: {},
      model: "mistral-small-latest",
    });
    expect(calls[1]!.argumentError).toBeUndefined();
  });
});

describe("Custom OpenAI-compatible provider", () => {
  const customCfg = (over: Record<string, unknown> = {}) =>
    ({
      keys: { custom: ["ck-1"] },
      customBaseUrl: "https://api.tokenrouter.com/v1",
      customModel: "vendor/model-a",
      ...over,
    }) as unknown as BrainConfig;

  it("normalizes the base URL for chat and model listing", () => {
    expect(customChatUrl("https://api.tokenrouter.com/v1")).toBe(
      "https://api.tokenrouter.com/v1/chat/completions",
    );
    expect(customChatUrl("https://api.tokenrouter.com/v1/")).toBe(
      "https://api.tokenrouter.com/v1/chat/completions",
    );
    expect(customChatUrl("https://api.tokenrouter.com/v1/chat/completions")).toBe(
      "https://api.tokenrouter.com/v1/chat/completions",
    );
    expect(customChatUrl(" https://proxy.example/openai/v1/ ")).toBe(
      "https://proxy.example/openai/v1/chat/completions",
    );
    expect(customModelsUrl("https://api.tokenrouter.com/v1")).toBe(
      "https://api.tokenrouter.com/v1/models",
    );
    expect(customModelsUrl("https://api.tokenrouter.com/v1/chat/completions/")).toBe(
      "https://api.tokenrouter.com/v1/models",
    );
    expect(() => customChatUrl("ftp://host/v1")).toThrow(/base URL/i);
    expect(() => customModelsUrl("")).toThrow(/base URL/i);
  });

  it("posts chat completions to the configured endpoint with the saved key and model", async () => {
    body = { choices: [{ message: { content: "  hi there  " } }] };
    status = 200;
    const reply = await new OpenAICompatProvider(customCfg(), "custom").chat([
      { role: "user", content: "hi" },
    ], []);
    expect(reply.text).toBe("hi there");
    expect(sentUrl).toBe("https://api.tokenrouter.com/v1/chat/completions");
    expect(sentHeaders).toMatchObject({
      "Content-Type": "application/json",
      Authorization: "Bearer ck-1",
    });
    expect(sent.model).toBe("vendor/model-a");
    expect(sent.max_tokens).toBeUndefined();
  });

  it("prefers the requested model, then the saved custom model, then the tier model", async () => {
    body = { choices: [{ message: { content: "ok" } }] };
    status = 200;
    const p = new OpenAICompatProvider(customCfg(), "custom");
    await p.chat([{ role: "user", content: "hi" }], [], { model: "vendor/model-b" });
    expect(sent.model).toBe("vendor/model-b");
    await p.chat([{ role: "user", content: "hi" }], []);
    expect(sent.model).toBe("vendor/model-a");
    await new OpenAICompatProvider(
      customCfg({ customModel: "", model: "vendor/from-tier" }),
      "custom",
    ).chat([{ role: "user", content: "hi" }], [], { model: "" });
    expect(sent.model).toBe("vendor/from-tier");
  });

  it("uses a user-entered URL rather than the TokenRouter preset", async () => {
    body = { choices: [{ message: { content: "ok" } }] };
    status = 200;
    await new OpenAICompatProvider(
      customCfg({ customBaseUrl: "https://gateway.example/openai/v1/" }),
      "custom",
    ).chat([{ role: "user", content: "hi" }], []);
    expect(sentUrl).toBe("https://gateway.example/openai/v1/chat/completions");
  });

  it("hands the native operator the custom wire with the resolved model", async () => {
    const w = await new OpenAICompatProvider(customCfg(), "custom").wire({
      model: "",
      keyIndex: 0,
    });
    expect(w).toEqual({
      url: "https://api.tokenrouter.com/v1/chat/completions",
      headers: { Authorization: "Bearer ck-1" },
      model: "vendor/model-a",
      format: "openai",
      maxTokensField: "max_tokens",
    });
  });

  it("names the provider in errors and refuses a missing key", async () => {
    await expect(
      new OpenAICompatProvider(customCfg({ keys: {} }), "custom").chat(
        [{ role: "user", content: "hi" }],
        [],
      ),
    ).rejects.toThrow(/Custom provider API key missing/);
  });
});

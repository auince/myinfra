import { createAgentSession, createExtensionRuntime, ModelRuntime, SessionManager,
  SettingsManager } from "@earendil-works/pi-coding-agent";
import { createAssistantMessageEventStream, InMemoryCredentialStore } from "@earendil-works/pi-ai";
import Ajv from "ajv";
import { Fault, requireThat } from "./policy.js";
import { instructions, parseAction, requestBody } from "./responses.js";

function emptyResources() {
  const extensions = { extensions: [], errors: [], runtime: createExtensionRuntime() };
  return {
    getExtensions: () => extensions,
    getSkills: () => ({ skills: [], diagnostics: [] }),
    getPrompts: () => ({ prompts: [], diagnostics: [] }),
    getThemes: () => ({ themes: [], diagnostics: [] }),
    getAgentsFiles: () => ({ agentsFiles: [] }),
    getSystemPrompt: () => instructions,
    getSystemPromptSource: () => undefined,
    getAppendSystemPrompt: () => [],
    getAppendSystemPromptSources: () => [],
    extendResources() {}, async reload() {},
  };
}

const cost = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };

// One ephemeral Pi session per search. Pi owns function dispatch and follow-up
// context. The controller owns payment checkpoints, budgets and the commit gate.
export async function search({ target, key, definitions, prompt, request, act }) {
  const ajv = new Ajv();
  const validators = new Map(definitions.map(t => [t.name, ajv.compile(t.parameters)]));
  const modelRuntime = await ModelRuntime.create({
    credentials: new InMemoryCredentialStore(), modelsPath: null,
    refreshOnCreate: false, allowModelNetwork: false,
  });
  let failure;
  let finished = false;
  function streamSimple(model, context, options) {
    const stream = createAssistantMessageEventStream();
    const message = { role: "assistant", content: [], provider: model.provider, model: model.id,
      api: model.api, timestamp: Date.now(), stopReason: "toolUse",
      usage: { ...cost, totalTokens: 0, cost: { ...cost, total: 0 } } };
    (async () => {
      try {
        requireThat(!failure && !finished && options.apiKey === key, "session_error");
        const body = requestBody(target, context);
        requireThat(body.tools.length === validators.size && body.tools.every(t => validators.has(t.name)),
          "unsafe_tools");
        const response = await request(body, options.signal);
        const toolCall = parseAction(response, validators);
        message.usage.input = response.usage?.input_tokens ?? 0;
        message.usage.output = response.usage?.output_tokens ?? 0;
        message.usage.totalTokens = message.usage.input + message.usage.output;
        stream.push({ type: "start", partial: message });
        message.content.push(toolCall);
        stream.push({ type: "toolcall_start", contentIndex: 0, partial: message });
        stream.push({ type: "toolcall_end", contentIndex: 0, toolCall, partial: message });
        stream.push({ type: "done", reason: "toolUse", message });
      } catch (error) {
        failure ??= error;
        stream.push({ type: "error", reason: "error",
          error: { ...message, stopReason: "error", errorMessage: "Request stopped" } });
      } finally {
        stream.end();
      }
    })();
    return stream;
  }
  const provider = "myinfra";
  modelRuntime.registerProvider(provider, {
    baseUrl: target.endpoint, api: "myinfra-responses", streamSimple,
    models: [{ id: target.model, name: target.model, reasoning: false, input: ["text"],
      cost, contextWindow: 128000, maxTokens: 16384 }],
  });
  await modelRuntime.setRuntimeApiKey(provider, key);
  const model = modelRuntime.getModel(provider, target.model);
  requireThat(model, "invalid_provider");
  const customTools = definitions.map(definition => ({
    ...definition, label: definition.name,
    async execute(callId, args) {
      try {
        const result = await act(definition.name, args, callId);
        finished = result.terminate;
        return { content: [{ type: "text", text: JSON.stringify(result.output) }], terminate: finished };
      } catch (error) {
        failure = error;
        return { content: [{ type: "text", text: "Stopped" }], terminate: true };
      }
    },
  }));
  const names = definitions.map(t => t.name);
  const { session } = await createAgentSession({
    cwd: "/", agentDir: "/nonexistent", modelRuntime, model, thinkingLevel: "off",
    sessionManager: SessionManager.inMemory("/"), resourceLoader: emptyResources(),
    settingsManager: SettingsManager.inMemory({
      compaction: { enabled: false }, retry: { enabled: false, provider: { maxRetries: 0 } },
      cacheWarming: "off",
    }),
    noTools: "all", tools: names, customTools,
  });
  try {
    const active = session.getActiveToolNames();
    requireThat(active.length === names.length && active.every(n => validators.has(n)), "unsafe_tools");
    await session.prompt(JSON.stringify(prompt), { expandPromptTemplates: false });
    if (failure) throw failure;
    if (!finished) throw new Fault("session_error");
  } finally {
    session.dispose();
  }
}

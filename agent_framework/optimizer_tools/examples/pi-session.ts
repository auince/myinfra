// Wiring example only. Host owns model selection, credentials and session lifecycle.
// Put pi-mcp.json in a private, empty agentDir as mcp.json. Use a clean, read-only cwd.
import {
  createAgentSession, createMcpExtension, DefaultResourceLoader,
  SessionManager, SettingsManager,
} from "@earendil-works/pi-coding-agent";

export async function managedSession(cwd: string, agentDir: string) {
  const settingsManager = SettingsManager.inMemory();
  const resourceLoader = new DefaultResourceLoader({
    cwd, agentDir, settingsManager,
    noExtensions: true, noSkills: true, noPromptTemplates: true,
    noThemes: true, noContextFiles: true,
    extensionFactories: [createMcpExtension()],
  });
  await resourceLoader.reload();
  const { session } = await createAgentSession({
    cwd, agentDir, settingsManager, resourceLoader,
    tools: ["mcp__myinfra__*"], sessionManager: SessionManager.inMemory(),
  });
  try {
    await session.bindExtensions({});
    return session; // Caller disposes the session after use.
  } catch (error) {
    session.dispose();
    throw error;
  }
}

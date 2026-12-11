import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { randomBytes } from 'node:crypto';
import { accessSync, constants, mkdtempSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, isAbsolute, join } from 'node:path';
import { findFreePort } from './ports.mjs';

const runProbe = promisify(execFile);

export function polarisFirstRun({ control, registerModel, env = process.env, platform = process.platform }) {
  const { STRATA_POLARIS_SERVER: server, STRATA_POLARIS_PROBE: probe, STRATA_POLARIS_MODEL: model } = env;
  const available = platform === 'linux' && !!control && [server, probe, model].every(value => value && isAbsolute(value));
  let launch;
  let profile;

  async function start() {
    for (const [label, path, mode] of [['server', server, constants.X_OK], ['probe', probe, constants.X_OK], ['GGUF', model, constants.R_OK]]) {
      try {
        if (!statSync(path).isFile()) throw new Error();
        accessSync(path, mode);
      } catch {
        throw new Error(`The configured Polaris ${label} is unavailable.`);
      }
    }

    const apiKey = randomBytes(32).toString('hex');
    const port = await findFreePort(0, '127.0.0.1', { tries: 0 });
    const baseUrl = `http://127.0.0.1:${port}`;
    const modelId = 'strata-polaris';
    const name = `polaris-desktop-${process.pid}-${randomBytes(4).toString('hex')}`;
    const directory = mkdtempSync(join(tmpdir(), 'strata-polaris-desktop-'));
    const configPath = join(directory, 'profile.json');
    try {
      writeFileSync(configPath, JSON.stringify({
        exe: server, cwd: dirname(server), args: [], tokenizer: dirname(model),
        model_name: modelId, host: '127.0.0.1', port, api_key: apiKey,
        polaris: { server, probe, model },
      }), { mode: 0o600 });
      await control.saveProfile(name, configPath);
      profile = name;
      const result = await control.start(name);
      if (result.generation_ready !== true || result.api_identity_verified !== true ||
          result.launch_attested !== true || result.api_url !== baseUrl) {
        throw new Error('Strata Control did not attest Polaris generation.');
      }
      registerModel({
        name: 'Vulkan Polaris', baseUrl: `${baseUrl}/v1`, apiKey,
        models: [{ id: modelId, name: 'Vulkan Polaris', contextMax: 512, vision: false, reasoning: false }],
      });
    } catch (error) {
      await stop();
      throw error;
    } finally {
      rmSync(directory, { recursive: true, force: true });
    }
  }

  async function stop() {
    if (!profile) return;
    const name = profile;
    profile = undefined;
    await control.stop(name).catch(() => {});
  }

  return {
    available,
    async detected() {
      if (!available) return false;
      try {
        const { stdout } = await runProbe(probe, [], { timeout: 10000 });
        return stdout.split(/\r?\n/).includes('POLARIS_PROBE=PASS');
      } catch {
        return false;
      }
    },
    start() {
      if (!available) throw new Error('Vulkan Polaris is not configured for this installation.');
      launch ??= start().catch(error => { launch = undefined; throw error; });
      return launch;
    },
    stop,
  };
}

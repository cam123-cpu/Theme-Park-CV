// @vitest-environment node
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { get } from "node:http";
import type { AddressInfo } from "node:net";
import { networkInterfaces, tmpdir } from "node:os";
import { join } from "node:path";
import { createServer, preview } from "vite";

/** What a GET gives: the status, or "refused" when the connection was ended without an answer. */
const ask = (host: string, port: number, name = "localhost") =>
  new Promise<number | string>((done) => {
    get({ host, port, path: "/", headers: { host: `${name}:${port}` } }, (r) => done(r.resume().statusCode ?? 0))
      .on("error", () => done("refused"));
  });

// The address of this computer in its network. A connection to it looks to Vite like one from another computer.
const own = Object.values(networkInterfaces()).flat().find((a) => a && !a.internal && a.family === "IPv4")?.address;

/** Another computer can say that its browser asked for "localhost": the app behind Vite then showed it the camera
 *  picture and let it press the buttons. */
test.each(["dev", "preview"])("the %s server started with --host answers only this computer", async (which) => {
  const folder = mkdtempSync(join(tmpdir(), "vite-"));
  writeFileSync(join(folder, "index.html"), "a built page"); // "preview" shows this one, so the test needs no build
  const options = { configFile: "vite.config.ts", cacheDir: folder, build: { outDir: folder }, logLevel: "silent" } as const;
  const how = { host: true, port: 0, strictPort: false };
  const server = which === "dev" ? await createServer({ ...options, server: how }) : await preview({ ...options, preview: how });
  try {
    if ("listen" in server) await server.listen();
    const { port } = server.httpServer!.address() as AddressInfo;
    expect(await ask("127.0.0.1", port)).toBe(200);
    if (own) expect(await ask(own, port)).toBe("refused");
  } finally {
    await server.close();
    rmSync(folder, { recursive: true, force: true });
  }
});

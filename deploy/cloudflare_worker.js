/**
 * Free Zero-Daemon Cloudflare Worker bridge for Nora's Discord Slash Commands (/major, /more, /ask).
 *
 * Environment Secrets required on Cloudflare Worker:
 *   - DISCORD_PUBLIC_KEY : Nora Application Public Key (printed by `python -m bot.register_commands`)
 *   - GITHUB_PAT         : GitHub Personal Access Token (fine-grained with Actions/Contents write)
 *   - GITHUB_REPO        : "devpryan7792/discord-bot"
 */

function hexToBytes(hex) {
  const bytes = new Uint8Array(hex.length / 2);
  for (let i = 0; i < bytes.length; i++) {
    bytes[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  }
  return bytes;
}

async function verifyDiscordSignature(request, bodyText, publicKeyHex) {
  const sigHex = request.headers.get("X-Signature-Ed25519");
  const timestamp = request.headers.get("X-Signature-Timestamp");
  if (!sigHex || !timestamp || !publicKeyHex) return false;

  const key = await crypto.subtle.importKey(
    "raw",
    hexToBytes(publicKeyHex),
    { name: "Ed25519" },
    false,
    ["verify"],
  );
  const message = new TextEncoder().encode(timestamp + bodyText);
  return crypto.subtle.verify("Ed25519", key, hexToBytes(sigHex), message);
}

export default {
  async fetch(request, env, ctx) {
    if (request.method !== "POST") {
      return new Response("Method Not Allowed", { status: 405 });
    }

    const bodyText = await request.text();
    const ok = await verifyDiscordSignature(request, bodyText, env.DISCORD_PUBLIC_KEY);
    if (!ok) {
      return new Response("Invalid request signature", { status: 401 });
    }

    const interaction = JSON.parse(bodyText);

    // Type 1: Discord endpoint PING handshake
    if (interaction.type === 1) {
      return Response.json({ type: 1 });
    }

    // Type 2: Application Slash Command (/major, /more, /ask)
    if (interaction.type === 2 && interaction.data) {
      const cmdName = interaction.data.name || "major";
      const opts = {};
      for (const opt of interaction.data.options || []) {
        opts[opt.name] = String(opt.value ?? "");
      }

      const dispatchPayload = {
        event_type: "nora_slash_command",
        client_payload: {
          mode: cmdName,
          window: opts.window || (cmdName === "major" ? "1w" : "48h"),
          domain: opts.domain || "all",
          query: opts.question || "",
          application_id: interaction.application_id,
          interaction_token: interaction.token,
        },
      };

      ctx.waitUntil(
        fetch(`https://api.github.com/repos/${env.GITHUB_REPO}/dispatches`, {
          method: "POST",
          headers: {
            Authorization: `Bearer ${env.GITHUB_PAT}`,
            Accept: "application/vnd.github+json",
            "User-Agent": "Nora-Cloudflare-Bridge/1.0",
            "Content-Type": "application/json",
          },
          body: JSON.stringify(dispatchPayload),
        }),
      );

      // Type 5: Deferred Channel Message ("Nora is thinking...")
      return Response.json({ type: 5 });
    }

    return Response.json({ type: 4, data: { content: "Unsupported interaction type." } });
  },
};

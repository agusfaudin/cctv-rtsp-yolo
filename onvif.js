const http = require("http");
const crypto = require("crypto");
const dgram = require("dgram");

const COMMON_ONVIF_PORTS = [80, 8000, 8080, 8899, 2020, 8081];

function buildWsSecurityHeader(username, password) {
  if (!username) return "";
  const nonceBytes = crypto.randomBytes(16);
  const created = new Date().toISOString();
  const sha1 = crypto.createHash("sha1");
  sha1.update(Buffer.concat([
    nonceBytes,
    Buffer.from(created, "utf8"),
    Buffer.from(password || "", "utf8")
  ]));
  const digest = sha1.digest("base64");
  const nonceB64 = nonceBytes.toString("base64");

  return `<s:Header>
    <Security s:mustUnderstand="1" xmlns="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-secext-1.0.xsd">
      <UsernameToken>
        <Username>${escapeXml(username)}</Username>
        <Password Type="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-username-token-profile-1.0#PasswordDigest">${digest}</Password>
        <Nonce EncodingType="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-soap-message-security-1.0#Base64Binary">${nonceB64}</Nonce>
        <Created xmlns="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-utility-1.0.xsd">${created}</Created>
      </UsernameToken>
    </Security>
  </s:Header>`;
}

function escapeXml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

function wrapSoap(bodyXml, username, password) {
  const header = buildWsSecurityHeader(username, password);
  return `<?xml version="1.0" encoding="UTF-8"?>
<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope"
  xmlns:tds="http://www.onvif.org/ver10/device/wsdl"
  xmlns:trt="http://www.onvif.org/ver10/media/wsdl"
  xmlns:tt="http://www.onvif.org/ver10/schema">
  ${header}
  <s:Body>${bodyXml}</s:Body>
</s:Envelope>`;
}

function soapPost(urlStr, soapXml, timeoutMs = 3500) {
  return new Promise((resolve, reject) => {
    let parsed;
    try {
      parsed = new URL(urlStr);
    } catch (err) {
      return reject(new Error(`URL ONVIF tidak valid: ${urlStr}`));
    }

    const req = http.request(
      {
        hostname: parsed.hostname,
        port: Number(parsed.port) || 80,
        path: parsed.pathname + parsed.search,
        method: "POST",
        timeout: timeoutMs,
        headers: {
          "Content-Type": "application/soap+xml; charset=utf-8",
          "Content-Length": Buffer.byteLength(soapXml, "utf8")
        }
      },
      (res) => {
        let data = "";
        res.on("data", (chunk) => { data += chunk; });
        res.on("end", () => {
          if (res.statusCode >= 400) {
            const faultMatch = data.match(/<(?:\w+:)?Text[^>]*>([^<]+)<\/(?:\w+:)?Text>/i);
            const reason = faultMatch ? faultMatch[1].trim() : `HTTP ${res.statusCode}`;
            return reject(new Error(reason));
          }
          resolve(data);
        });
      }
    );

    req.on("timeout", () => {
      req.destroy(new Error(`Timeout menghubungi ${parsed.hostname}:${parsed.port || 80}`));
    });
    req.on("error", reject);
    req.write(soapXml, "utf8");
    req.end();
  });
}

function extractTag(xml, tagName) {
  const re = new RegExp(`<(?:\\w+:)?${tagName}[^>]*>([^<]+)<\\/(?:\\w+:)?${tagName}>`, "i");
  const m = xml.match(re);
  return m ? m[1].trim() : "";
}

function parseProfiles(xml) {
  const profiles = [];
  const blockRe = /<(?:\w+:)?Profiles\b([^>]*)>([\s\S]*?)<\/(?:\w+:)?Profiles>/gi;
  let match;
  while ((match = blockRe.exec(xml)) !== null) {
    const attrs = match[1];
    const body = match[2];
    const tokenMatch = attrs.match(/token=["']([^"']+)["']/i);
    if (!tokenMatch) continue;
    const token = tokenMatch[1];
    const name = extractTag(body, "Name") || token;
    const width = extractTag(body, "Width");
    const height = extractTag(body, "Height");
    const encoding = extractTag(body, "Encoding");
    profiles.push({
      token,
      name,
      encoding: encoding || undefined,
      resolution: width && height ? `${width}x${height}` : undefined
    });
  }
  return profiles;
}

function injectRtspCredentials(rtspUrl, username, password) {
  if (!rtspUrl || !username) return rtspUrl;
  try {
    const u = new URL(rtspUrl);
    if (!u.username) {
      u.username = username;
      u.password = password || "";
      return u.toString();
    }
    return rtspUrl;
  } catch (_) {
    return rtspUrl;
  }
}

async function probeSinglePort(host, port, username, password) {
  const deviceUrl = `http://${host}:${port}/onvif/device_service`;

  // 1. GetCapabilities (Media)
  const capBody = `<tds:GetCapabilities><tds:Category>Media</tds:Category></tds:GetCapabilities>`;
  const capRes = await soapPost(deviceUrl, wrapSoap(capBody, username, password));

  const mediaBlock = capRes.match(/<(?:\w+:)?Media\b[^>]*>([\s\S]*?)<\/(?:\w+:)?Media>/i);
  let mediaUrl = mediaBlock ? extractTag(mediaBlock[1], "XAddr") : "";
  if (!mediaUrl) {
    mediaUrl = `http://${host}:${port}/onvif/media_service`;
  }

  // 2. GetProfiles
  const profBody = `<trt:GetProfiles/>`;
  const profRes = await soapPost(mediaUrl, wrapSoap(profBody, username, password));
  const profiles = parseProfiles(profRes);
  if (profiles.length === 0) {
    throw new Error("ONVIF merespons, tetapi tidak ditemukan profile video.");
  }

  // 3. GetStreamUri for each profile
  const streams = [];
  for (const p of profiles) {
    const uriBody = `<trt:GetStreamUri>
      <trt:StreamSetup>
        <tt:Stream>RTP-Unicast</tt:Stream>
        <tt:Transport><tt:Protocol>RTSP</tt:Protocol></tt:Transport>
      </trt:StreamSetup>
      <trt:ProfileToken>${escapeXml(p.token)}</trt:ProfileToken>
    </trt:GetStreamUri>`;
    try {
      const uriRes = await soapPost(mediaUrl, wrapSoap(uriBody, username, password));
      const rawUri = extractTag(uriRes, "Uri").replace(/&amp;/g, "&");
      if (rawUri) {
        streams.push({
          ...p,
          rtspUrl: injectRtspCredentials(rawUri, username, password)
        });
      }
    } catch (_) {}
  }

  if (streams.length === 0) {
    throw new Error("Profile ONVIF ditemukan, tetapi gagal mengambil RTSP StreamUri.");
  }

  return {
    host,
    port,
    deviceUrl,
    mediaUrl,
    streams
  };
}

async function probeOnvif({ host, port, username = "", password = "" }) {
  const cleanHost = String(host || "").trim();
  if (!cleanHost) {
    throw new Error("IP / Host ONVIF wajib diisi.");
  }

  const ports = port ? [Number(port)] : COMMON_ONVIF_PORTS;
  let lastError = null;

  for (const p of ports) {
    if (!Number.isInteger(p) || p <= 0 || p > 65535) continue;
    try {
      return await probeSinglePort(cleanHost, p, username, password);
    } catch (err) {
      lastError = err;
      // If auth failed on this port, don't keep scanning other ports
      if (/authorized|auth|security|password|401|403/i.test(err.message)) {
        throw new Error(`Autentikasi ONVIF gagal di ${cleanHost}:${p} (${err.message}). Periksa username/password kamera.`);
      }
    }
  }

  throw new Error(
    `Tidak dapat terhubung ke layanan ONVIF di ${cleanHost} (port ${ports.join(", ")}): ${lastError ? lastError.message : "tidak ada respons"}`
  );
}

function discoverOnvif(timeoutMs = 2500) {
  return new Promise((resolve) => {
    const devices = new Map();
    const socket = dgram.createSocket({ type: "udp4", reuseAddr: true });
    const msgId = `urn:uuid:${crypto.randomUUID()}`;
    const probeXml = `<?xml version="1.0" encoding="UTF-8"?>
<e:Envelope xmlns:e="http://www.w3.org/2003/05/soap-envelope"
  xmlns:w="http://schemas.xmlsoap.org/ws/2004/08/addressing"
  xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery"
  xmlns:dn="http://www.onvif.org/ver10/network/wsdl">
  <e:Header>
    <w:MessageID>${msgId}</w:MessageID>
    <w:To e:mustUnderstand="true">urn:schemas-xmlsoap-org:ws:2005:04:discovery</w:To>
    <w:Action a:mustUnderstand="true" xmlns:a="http://schemas.xmlsoap.org/ws/2004/08/addressing">http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</w:Action>
  </e:Header>
  <e:Body>
    <d:Probe><d:Types>dn:NetworkVideoTransmitter</d:Types></d:Probe>
  </e:Body>
</e:Envelope>`;

    socket.on("message", (msg, rinfo) => {
      const xml = msg.toString("utf8");
      const xaddrs = extractTag(xml, "XAddrs");
      if (!xaddrs) return;
      const firstUrl = xaddrs.split(/\s+/)[0];
      let port = 80;
      try {
        const u = new URL(firstUrl);
        port = Number(u.port) || 80;
      } catch (_) {}
      devices.set(rinfo.address, {
        host: rinfo.address,
        port,
        xaddrs: firstUrl
      });
    });

    socket.on("error", () => {});

    socket.bind(() => {
      try {
        socket.setBroadcast(true);
        const buf = Buffer.from(probeXml, "utf8");
        socket.send(buf, 0, buf.length, 3702, "239.255.255.250");
      } catch (_) {}
    });

    setTimeout(() => {
      try { socket.close(); } catch (_) {}
      resolve(Array.from(devices.values()));
    }, timeoutMs);
  });
}

module.exports = {
  probeOnvif,
  discoverOnvif
};

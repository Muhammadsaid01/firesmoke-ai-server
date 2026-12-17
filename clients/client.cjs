const net = require('node:net');
const fs = require('node:fs');
const path = require('node:path');
const { randomUUID } = require('node:crypto');

const [port, host, ...files] = process.argv.slice(2);
if (!host || !files.length || !Number.isInteger(Number(port)) || +port < 1 || +port > 65535) {
  console.error('Usage: node client.cjs PORT HOST IMAGE [IMAGE ...]');
  process.exit(2);
}

let index = 0;
let uid;
let response = '';
const socket = net.createConnection(Number(port), host, sendImage);
socket.setTimeout(45000, () => socket.destroy(new Error('Response timed out')));
socket.setEncoding('utf8');

function sendImage() {
  try {
    const file = files[index];
    const image = fs.readFileSync(file);
    if (!image.length || image.length > 2 * 1024 * 1024) throw Error('Expected an image of 1 byte to 2 MiB');
    uid = randomUUID();
    const request = {kind: 'fire', uid, camera_index: 0, lane_index: 0, keep_alive: index + 1 < files.length,
      fname: path.basename(file), time: Date.now(), content: Array.from(image)};
    const json = JSON.stringify(request).replace(/\$/g, '\\u0024');
    socket.write('#####' + json + '$$$$$');
  } catch (err) {
    socket.destroy(err);
  }
}

socket.on('data', chunk => {
  response += chunk;
  if (response.length > 2 * 1024 * 1024) return socket.destroy(new Error('Response too large'));
  const end = response.indexOf('$$$$$');
  if (end < 0) return;
  try {
    if (!response.startsWith('#####') || end + 5 !== response.length) throw Error('Unexpected frame');
    const result = JSON.parse(response.slice(5, end));
    if (result.ok && result.uid !== uid) throw Error('Response UID mismatch');
    console.log(JSON.stringify(result, null, 2));
    if (!result.ok) {
      process.exitCode = 1;
      socket.end();
      return;
    }
    index++;
    response = '';
    if (index === files.length) socket.end();
    else sendImage();
  } catch (err) {
    socket.destroy(err);
  }
});
socket.on('end', () => {
  if (index < files.length && !process.exitCode) socket.destroy(new Error('Incomplete response'));
});
socket.on('error', err => { console.error(err.message); process.exitCode = 1; });

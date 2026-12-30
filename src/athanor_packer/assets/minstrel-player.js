/*!
 * <minstrel-player> — Drop-in Interactive Runepact (.sasplay v2/v3) Web Component
 * Signals & Sorcery · MIT / Apache-2.0
 *
 * Standalone CDN/static archive usage (zero backend required):
 *   <script src="https://signalsandsorceryapi.com/minstrel-player.js" defer></script>
 *   <minstrel-player src="https://cdn.example.com/neon-chase.sasplay" title="Neon Chase"></minstrel-player>
 *
 * Hosted Minstrel song usage (automatic low-bandwidth adaptation on 2G/3G/Save-Data):
 *   <minstrel-player song="0123456789ABCDEF" quality="auto"></minstrel-player>
 *
 * Programmatic API for games & interactive apps:
 *   player.play();
 *   player.stop();
 *   player.setStay(true);
 *   player.jumpToScene('combat');
 *   player.jumpToTag('boss');
 *   player.setVolume(0.8);
 */
(() => {
  'use strict';

  if (typeof window === 'undefined' || !window.customElements || window.customElements.get('minstrel-player')) {
    return;
  }

  const DEFAULT_API = (() => {
    try {
      const cur = document.currentScript && document.currentScript.src;
      if (cur) return new URL(cur, location.href).origin;
    } catch {}
    return 'https://signalsandsorceryapi.com';
  })();

  // ---------------------------------------------------------------------------
  // Minimal Stored-ZIP Reader (unflagged/UTF-8 stored .sasplay archives)
  // ---------------------------------------------------------------------------
  function parseStoredZip(bytes) {
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    let eocd = -1;
    const minOff = Math.max(0, bytes.byteLength - 65557);
    for (let i = bytes.byteLength - 22; i >= minOff; i--) {
      if (view.getUint32(i, true) === 0x06054b50) {
        eocd = i;
        break;
      }
    }
    if (eocd < 0) throw new Error('Invalid .sasplay archive: missing ZIP end record');
    const count = view.getUint16(eocd + 10, true);
    const cdSize = view.getUint32(eocd + 12, true);
    const cdOffset = view.getUint32(eocd + 16, true);
    if (cdOffset + cdSize > eocd) throw new Error('Invalid .sasplay archive: corrupt central directory');

    const dec = new TextDecoder('utf-8');
    const members = new Map();
    let pos = cdOffset;
    for (let idx = 0; idx < count; idx++) {
      if (pos + 46 > cdOffset + cdSize || view.getUint32(pos, true) !== 0x02014b50) {
        throw new Error('Invalid .sasplay archive: malformed central directory entry');
      }
      const method = view.getUint16(pos + 10, true);
      if (method !== 0) throw new Error('Invalid .sasplay archive: members must be stored uncompressed');
      const size = view.getUint32(pos + 24, true);
      const nameLen = view.getUint16(pos + 28, true);
      const extraLen = view.getUint16(pos + 30, true);
      const commentLen = view.getUint16(pos + 32, true);
      const localOff = view.getUint32(pos + 42, true);
      const name = dec.decode(bytes.subarray(pos + 46, pos + 46 + nameLen));
      pos += 46 + nameLen + extraLen + commentLen;

      if (localOff + 30 > bytes.byteLength || view.getUint32(localOff, true) !== 0x04034b50) {
        throw new Error(`Invalid .sasplay archive: missing local header for ${name}`);
      }
      const lName = view.getUint16(localOff + 26, true);
      const lExtra = view.getUint16(localOff + 28, true);
      const dataStart = localOff + 30 + lName + lExtra;
      if (dataStart + size > bytes.byteLength) {
        throw new Error(`Invalid .sasplay archive: truncated member ${name}`);
      }
      members.set(name, bytes.subarray(dataStart, dataStart + size));
    }
    return members;
  }

  // ---------------------------------------------------------------------------
  // Pure-JS RFC 9639 Stereo 16-bit FLAC + PCM16 WAV Decoder -> Float32 Planar
  // ---------------------------------------------------------------------------
  class BitReader {
    constructor(data, start) {
      this.data = data;
      this.start = start;
      this.pos = 0;
      this.bits = Math.max(0, data.length - start) * 8;
    }
    uint(count) {
      if (count === 0) return 0;
      if (this.pos + count > this.bits) throw new Error('FLAC frame truncated');
      let value = 0;
      let left = count;
      while (left > 0) {
        const at = this.start + (this.pos >> 3);
        const offset = this.pos & 7;
        const take = Math.min(8 - offset, left);
        const piece = (this.data[at] >> (8 - offset - take)) & ((1 << take) - 1);
        value = value * (1 << take) + piece;
        this.pos += take;
        left -= take;
      }
      return value;
    }
    sint(count) {
      const v = this.uint(count);
      return count && v >= 2 ** (count - 1) ? v - 2 ** count : v;
    }
    unary() {
      let count = 0;
      let at = this.start + (this.pos >> 3);
      let offset = this.pos & 7;
      const end = this.start + (this.bits >> 3);
      while (at < end) {
        const b = (this.data[at] << offset) & 0xff;
        if (b) {
          const z = Math.clz32(b) - 24;
          this.pos += count + z + 1;
          return count + z;
        }
        count += 8 - offset;
        offset = 0;
        at++;
      }
      throw new Error('FLAC unary overrun');
    }
  }

  const FIXED_COEFFS = [[], [1], [2, -1], [3, -3, 1], [4, -6, 4, -1]];

  function utf8Len(first) {
    for (let n = 2; n < 8; n++) if (!((first << n) & 0x80)) return n;
    return 8;
  }

  function decodeResidual(bits, size, order, out) {
    const method = bits.uint(2);
    if (method > 1) throw new Error('Unsupported FLAC residual method');
    const width = method === 0 ? 4 : 5;
    const esc = method === 0 ? 15 : 31;
    const pOrder = bits.uint(4);
    const parts = 1 << pOrder;
    let at = order;
    for (let p = 0; p < parts; p++) {
      const count = (size >> pOrder) - (p === 0 ? order : 0);
      const k = bits.uint(width);
      if (k === esc) {
        const raw = bits.uint(5);
        for (let n = 0; n < count; n++) out[at++] = bits.sint(raw);
      } else {
        const mul = 2 ** k;
        for (let n = 0; n < count; n++) {
          const u = bits.unary() * mul + bits.uint(k);
          out[at++] = u % 2 ? -(u + 1) / 2 : u / 2;
        }
      }
    }
  }

  function decodeSubframe(bits, size, depth) {
    if (bits.uint(1)) throw new Error('Invalid FLAC subframe padding');
    const kind = bits.uint(6);
    let wasted = 0;
    if (bits.uint(1)) wasted = bits.unary() + 1;
    const w = depth - wasted;
    const out = new Float64Array(size);
    if (kind === 0) {
      out.fill(bits.sint(w));
    } else if (kind === 1) {
      for (let i = 0; i < size; i++) out[i] = bits.sint(w);
    } else if (kind >= 8 && kind <= 12) {
      const order = kind - 8;
      for (let i = 0; i < order; i++) out[i] = bits.sint(w);
      decodeResidual(bits, size, order, out);
      const c = FIXED_COEFFS[order];
      for (let n = order; n < size; n++) {
        let s = 0;
        for (let i = 0; i < order; i++) s += c[i] * out[n - 1 - i];
        out[n] += s;
      }
    } else if (kind >= 32) {
      const order = kind - 31;
      for (let i = 0; i < order; i++) out[i] = bits.sint(w);
      const prec = bits.uint(4) + 1;
      const shift = bits.sint(5);
      const c = new Array(order);
      for (let i = 0; i < order; i++) c[i] = bits.sint(prec);
      decodeResidual(bits, size, order, out);
      const scale = 2 ** Math.abs(shift);
      for (let n = order; n < size; n++) {
        let s = 0;
        for (let i = 0; i < order; i++) s += c[i] * out[n - 1 - i];
        out[n] += shift >= 0 ? Math.floor(s / scale) : s * scale;
      }
    } else {
      throw new Error(`Unsupported FLAC subframe ${kind}`);
    }
    if (wasted) {
      const scale = 2 ** wasted;
      for (let i = 0; i < size; i++) out[i] *= scale;
    }
    return out;
  }

  function decodeFlacToPlanar(data) {
    if (data[0] !== 0x66 || data[1] !== 0x4c || data[2] !== 0x61 || data[3] !== 0x43) {
      throw new Error('Not a FLAC member');
    }
    let at = 4;
    let totalFrames = 0;
    let sampleRate = 48000;
    for (;;) {
      const last = data[at] >> 7;
      const kind = data[at] & 0x7f;
      const len = (data[at + 1] << 16) | (data[at + 2] << 8) | data[at + 3];
      if (kind === 0 && len === 34) {
        const b = data.subarray(at + 4, at + 38);
        sampleRate = (b[10] << 12) | (b[11] << 4) | (b[12] >> 4);
        totalFrames = (b[13] & 15) * 2 ** 32 + (((b[14] << 24) | (b[15] << 16) | (b[16] << 8) | b[17]) >>> 0);
      }
      at += 4 + len;
      if (last) break;
    }
    const leftOut = new Float32Array(totalFrames);
    const rightOut = new Float32Array(totalFrames);
    let writePos = 0;
    const inv = 1 / 32768;

    while (at < data.length && writePos < totalFrames) {
      if (data[at] !== 0xff || data[at + 1] >> 1 !== 0x7c) throw new Error('FLAC sync lost');
      const code = data[at + 2] >> 4;
      const rateCode = data[at + 2] & 15;
      const assignment = data[at + 3] >> 4;
      let cur = at + 4;
      const first = data[cur];
      cur += first < 0x80 ? 1 : utf8Len(first);
      let size = 4096;
      if (code === 1) size = 192;
      else if (code >= 2 && code <= 5) size = 576 << (code - 2);
      else if (code === 6) { size = data[cur] + 1; cur += 1; }
      else if (code === 7) { size = ((data[cur] << 8) | data[cur + 1]) + 1; cur += 2; }
      else if (code >= 8) size = 256 << (code - 8);
      if (rateCode === 12) cur += 1;
      else if (rateCode === 13 || rateCode === 14) cur += 2;
      cur += 1; // header CRC-8

      const bits = new BitReader(data, cur);
      const depths = assignment === 8 ? [16, 17] : assignment === 9 ? [17, 16] : assignment === 10 ? [16, 17] : [16, 16];
      const a = decodeSubframe(bits, size, depths[0]);
      const b = decodeSubframe(bits, size, depths[1]);
      for (let i = 0; i < size && writePos + i < totalFrames; i++) {
        let l = a[i];
        let r = b[i];
        if (assignment === 8) r = a[i] - b[i];
        else if (assignment === 9) l = a[i] + b[i];
        else if (assignment === 10) {
          const side = b[i];
          const mid = a[i] * 2 + (((side % 2) + 2) % 2);
          l = Math.floor((mid + side) / 2);
          r = Math.floor((mid - side) / 2);
        }
        leftOut[writePos + i] = l * inv;
        rightOut[writePos + i] = r * inv;
      }
      writePos += size;
      at = cur + Math.ceil(bits.pos / 8) + 2; // +2 for CRC-16
    }
    return { left: leftOut, right: rightOut, frames: totalFrames, sampleRate };
  }

  function decodeWavToPlanar(data) {
    const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
    let pos = 12;
    let channels = 2;
    let sampleRate = 48000;
    let bits = 16;
    let dataOff = 44;
    let dataLen = data.byteLength - 44;
    while (pos + 8 <= data.byteLength) {
      const id = view.getUint32(pos, false);
      const len = view.getUint32(pos + 4, true);
      if (id === 0x666d7420) {
        channels = view.getUint16(pos + 10, true);
        sampleRate = view.getUint32(pos + 12, true);
        bits = view.getUint16(pos + 22, true);
      } else if (id === 0x64617461) {
        dataOff = pos + 8;
        dataLen = Math.min(len, data.byteLength - dataOff);
        break;
      }
      pos += 8 + len + (len & 1);
    }
    const stride = channels * (bits >> 3);
    const frames = Math.floor(dataLen / stride);
    const left = new Float32Array(frames);
    const right = new Float32Array(frames);
    const inv = 1 / 32768;
    for (let i = 0; i < frames; i++) {
      const base = dataOff + i * stride;
      const l = view.getInt16(base, true) * inv;
      const r = channels > 1 ? view.getInt16(base + 2, true) * inv : l;
      left[i] = l;
      right[i] = r;
    }
    return { left, right, frames, sampleRate };
  }

  function isConstrainedNetwork() {
    try {
      const conn = navigator.connection;
      if (!conn) return false;
      if (conn.saveData === true) return true;
      if (['slow-2g', '2g', '3g'].includes(conn.effectiveType)) return true;
      if (typeof conn.downlink === 'number' && conn.downlink > 0 && conn.downlink < 1.5) return true;
    } catch {}
    return false;
  }

  const STYLES = `
    :host {
      display: block;
      font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif;
      color: #f3f4f1;
      max-width: 560px;
    }
    .mp-card {
      background: linear-gradient(180deg, #182127 0%, #12181d 100%);
      border: 1px solid #485b63;
      border-radius: 14px;
      padding: 14px 16px;
      box-shadow: 0 14px 36px rgba(0, 0, 0, 0.42);
    }
    .mp-head {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 10px;
    }
    .mp-title {
      font-weight: 700;
      font-size: 15px;
      color: #f3f4f1;
      margin: 0;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .mp-badge {
      font: 600 10px/1 ui-monospace, SFMono-Regular, Menlo, monospace;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: #8aebbd;
      text-decoration: none;
      flex-shrink: 0;
    }
    .mp-controls {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      margin-bottom: 10px;
    }
    button {
      font: 600 13px/1.2 inherit;
      min-height: 36px;
      padding: 6px 14px;
      border-radius: 8px;
      border: 1.5px solid #6af2c5;
      background: #6af2c5;
      color: #081813;
      cursor: pointer;
    }
    button[disabled] { opacity: 0.48; cursor: default; }
    button.mp-quiet {
      background: #22272e;
      color: #f3f4f1;
      border-color: #485b63;
      border-radius: 999px;
    }
    button.mp-quiet[aria-pressed="true"] {
      border-color: #6af2c5;
      background: rgba(106, 242, 197, 0.16);
      color: #6af2c5;
    }
    .mp-flow {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
      margin: 0 0 8px;
      padding: 0;
      list-style: none;
    }
    .mp-scene-btn {
      display: inline-flex;
      flex-direction: column;
      align-items: flex-start;
      min-height: 40px;
      padding: 5px 11px;
      border-radius: 9px;
      border: 1.5px solid rgba(106, 242, 197, 0.42);
      background: #1d272f;
      color: #f3f4f1;
      font: 700 12px/1.15 ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    .mp-scene-btn::before {
      content: attr(data-eyebrow);
      font-size: 9px;
      font-weight: 600;
      letter-spacing: 0.08em;
      color: #8aebbd;
      margin-bottom: 2px;
    }
    .mp-scene-btn[aria-current="true"] {
      border-color: #6af2c5;
      background: rgba(106, 242, 197, 0.2);
      color: #6af2c5;
      box-shadow: 0 0 12px rgba(106, 242, 197, 0.22);
    }
    .mp-trans {
      display: inline-flex;
      align-items: center;
      padding: 2px 8px;
      border-radius: 999px;
      border: 1px dashed #485b63;
      font: 500 11px/1.3 ui-monospace, SFMono-Regular, Menlo, monospace;
      color: #9eb0bc;
    }
    .mp-trans.is-playing {
      border-style: solid;
      border-color: #6af2c5;
      color: #6af2c5;
      background: rgba(106, 242, 197, 0.16);
    }
    .mp-status {
      margin: 0;
      font: 12px/1.35 ui-monospace, SFMono-Regular, Menlo, monospace;
      color: #9eb0bc;
    }
  `;

  class MinstrelPlayerElement extends HTMLElement {
    static get observedAttributes() {
      return ['src', 'song', 'title', 'api', 'quality'];
    }

    constructor() {
      super();
      this._shadow = this.attachShadow({ mode: 'open' });
      this._ctx = null;
      this._gain = null;
      this._volume = 1;
      this._playing = false;
      this._stay = false;
      this._queuedIdx = null;
      this._activeIdx = -1;
      this._activeSources = [];
      this._timers = [];
      this._plan = null;
      this._buffers = new Map();
      this._members = null;
      this._renderShell();
    }

    connectedCallback() {
      void this._loadFromAttributes();
    }

    disconnectedCallback() {
      this.stop();
    }

    attributeChangedCallback(name, oldVal, newVal) {
      if (oldVal === newVal || !this.isConnected) return;
      if (name === 'title' && this._titleEl && newVal) {
        this._titleEl.textContent = newVal;
        return;
      }
      if (name === 'src' || name === 'song' || name === 'quality' || name === 'api') {
        void this._loadFromAttributes();
      }
    }

    _renderShell() {
      this._shadow.innerHTML = `
        <style>${STYLES}</style>
        <div class="mp-card" part="card">
          <div class="mp-head">
            <p class="mp-title" id="mp-title">Minstrel Interactive Track</p>
            <a class="mp-badge" id="mp-link" href="https://signalsandsorcery.com" target="_blank" rel="noopener noreferrer">Minstrel ↗</a>
          </div>
          <div class="mp-controls">
            <button type="button" id="mp-play" disabled>Play</button>
            <button type="button" id="mp-stay" class="mp-quiet" aria-pressed="false" hidden>Stay</button>
          </div>
          <ol class="mp-flow" id="mp-flow"></ol>
          <p class="mp-status" id="mp-status" role="status" aria-live="polite">Ready.</p>
        </div>
      `;
      this._titleEl = this._shadow.getElementById('mp-title');
      this._linkEl = this._shadow.getElementById('mp-link');
      this._playBtn = this._shadow.getElementById('mp-play');
      this._stayBtn = this._shadow.getElementById('mp-stay');
      this._flowEl = this._shadow.getElementById('mp-flow');
      this._statusEl = this._shadow.getElementById('mp-status');

      this._playBtn.addEventListener('click', () => {
        if (this._playing) this.stop();
        else void this.play();
      });
      this._stayBtn.addEventListener('click', () => {
        this.setStay(!this._stay);
      });
    }

    _setStatus(msg) {
      if (this._statusEl) this._statusEl.textContent = msg;
    }

    _emit(name, detail) {
      this.dispatchEvent(new CustomEvent(name, { detail, bubbles: true, composed: true }));
    }

    async _loadFromAttributes() {
      this.stop();
      this._plan = null;
      this._members = null;
      this._buffers.clear();
      this._flowEl.replaceChildren();
      this._playBtn.disabled = true;

      const explicitTitle = this.getAttribute('title');
      if (explicitTitle) this._titleEl.textContent = explicitTitle;

      const src = this.getAttribute('src');
      const songId = this.getAttribute('song');
      const apiOrigin = (this.getAttribute('api') || DEFAULT_API).replace(/\/+$/, '');
      const qualityAttr = (this.getAttribute('quality') || 'auto').toLowerCase();

      try {
        let archiveUrl = src;
        let usedLow = false;
        if (!archiveUrl && songId) {
          this._linkEl.href = `${apiOrigin}/s/${encodeURIComponent(songId)}`;
          this._setStatus('Loading song metadata…');
          const res = await fetch(`${apiOrigin}/v1/songs/${encodeURIComponent(songId)}`, {
            cache: 'no-store',
            credentials: 'omit',
          });
          if (res.status === 401) {
            this._setStatus('Sign in on Minstrel to listen to this private/unlisted track.');
            return;
          }
          if (!res.ok) throw new Error(`Song unavailable (HTTP ${res.status})`);
          const meta = await res.json();
          if (!explicitTitle && meta.title) this._titleEl.textContent = meta.title;
          const wantLow = qualityAttr === 'low' || (qualityAttr === 'auto' && isConstrainedNetwork());
          const chosen = (wantLow && meta.lowArchiveUrl) ? meta.lowArchiveUrl : meta.archiveUrl;
          usedLow = Boolean(wantLow && meta.lowArchiveUrl);
          archiveUrl = new URL(chosen, apiOrigin).href;
        }
        if (!archiveUrl) {
          this._setStatus('Set src="...sasplay" or song="<id>".');
          return;
        }

        this._setStatus(usedLow ? 'Downloading low-data .sasplay…' : 'Downloading .sasplay…');
        const resp = await fetch(archiveUrl);
        if (!resp.ok) throw new Error(`Download failed (HTTP ${resp.status})`);
        const raw = new Uint8Array(await resp.arrayBuffer());
        this._members = parseStoredZip(raw);
        const manifestBytes = this._members.get('manifest.json');
        if (!manifestBytes) throw new Error('Missing manifest.json in .sasplay archive');
        const manifestText = new TextDecoder('utf-8').decode(manifestBytes).replace(/^\ufeff/, '');
        const manifest = JSON.parse(manifestText);
        this._buildPlan(manifest, explicitTitle);
        this._playBtn.disabled = false;
        this._setStatus(usedLow ? 'Ready (low-data stream).' : 'Ready to play.');
        this._emit('minstrel-state', { state: 'ready', lowData: usedLow });
      } catch (err) {
        this._setStatus(err instanceof Error ? err.message : 'Could not load .sasplay');
        this._emit('minstrel-state', { state: 'error', message: String(err) });
      }
    }

    _buildPlan(manifest, explicitTitle) {
      const scenesMap = (manifest.song && manifest.song.scenes) || {};
      const arrangement = (manifest.song && manifest.song.arrangement) || [];
      const assets = manifest.assets || {};
      const treatments = (manifest.edits && manifest.edits.treatments) || [];
      const staySpec = manifest.edits && manifest.edits.artistStay;
      const sr = manifest.sampleRateHz || 48000;

      if (!explicitTitle && manifest.song && manifest.song.id) {
        this._titleEl.textContent = manifest.song.id;
      }

      const endKey = (ep) => (ep && ep.kind === 'scene' ? ep.sceneId : 'silence');
      const treatByPair = new Map();
      for (const tr of treatments) {
        treatByPair.set(`${endKey(tr.from)}->${endKey(tr.to)}`, tr);
      }

      const occurrences = arrangement.map((row, idx) => {
        const sid = row.scene;
        const sc = scenesMap[sid] || {};
        return {
          idx,
          instance: row.instance || `${sid}-${idx + 1}`,
          sceneId: sid,
          name: sc.displayName || sid,
          asset: sc.asset,
          frames: (assets[sc.asset] && assets[sc.asset].frames) || 0,
          tags: Array.isArray(sc.tags) ? sc.tags : [],
          energy: typeof sc.energy === 'number' ? sc.energy : null,
        };
      });

      this._plan = { manifest, assets, occurrences, treatByPair, staySpec, sr };
      this._stayBtn.hidden = !staySpec;
      this._renderFlow();
    }

    _renderFlow() {
      this._flowEl.replaceChildren();
      if (!this._plan) return;
      const { occurrences, treatByPair, assets, sr } = this._plan;
      occurrences.forEach((occ, idx) => {
        const li = document.createElement('li');
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'mp-scene-btn';
        btn.dataset.idx = String(idx);
        btn.dataset.eyebrow = `SCENE ${idx + 1}`;
        const tagSuffix = occ.tags.length ? ` · ${occ.tags[0]}` : '';
        btn.textContent = `${occ.name}${tagSuffix}`;
        btn.addEventListener('click', () => this.jumpToIndex(idx));
        li.appendChild(btn);
        this._flowEl.appendChild(li);

        const nextOcc = occurrences[(idx + 1) % occurrences.length];
        const tr = treatByPair.get(`${occ.sceneId}->${nextOcc.sceneId}`);
        if (tr && occurrences.length > 1) {
          const joinFrames = (assets[tr.overlapAsset] && assets[tr.overlapAsset].frames) || 0;
          const secs = Math.max(0.1, joinFrames / sr).toFixed(1);
          const tLi = document.createElement('li');
          tLi.className = 'mp-trans';
          tLi.dataset.pair = `${occ.sceneId}->${nextOcc.sceneId}`;
          const isLoop = idx === occurrences.length - 1;
          tLi.textContent = isLoop ? `↻ Loop · ${secs}s ↩` : `⇄ Transition · ${secs}s →`;
          this._flowEl.appendChild(tLi);
        }
      });
    }

    _ensureAudio() {
      if (!this._ctx) {
        const Ctor = window.AudioContext || window.webkitAudioContext;
        this._ctx = new Ctor({ sampleRate: (this._plan && this._plan.sr) || 48000 });
        this._gain = this._ctx.createGain();
        this._gain.gain.value = this._volume;
        this._gain.connect(this._ctx.destination);
      }
      if (this._ctx.state === 'suspended') {
        void this._ctx.resume();
      }
    }

    _decodeAsset(assetId) {
      if (this._buffers.has(assetId)) return this._buffers.get(assetId);
      const pin = this._plan.assets[assetId];
      if (!pin) throw new Error(`Missing asset pin ${assetId}`);
      const raw = this._members.get(pin.path);
      if (!raw) throw new Error(`Missing archive member ${pin.path}`);
      const decoded = pin.codec === 'flac' || pin.path.endsWith('.flac')
        ? decodeFlacToPlanar(raw)
        : decodeWavToPlanar(raw);
      const buf = this._ctx.createBuffer(2, decoded.frames, decoded.sampleRate);
      buf.copyToChannel(decoded.left, 0);
      buf.copyToChannel(decoded.right, 1);
      this._buffers.set(assetId, buf);
      return buf;
    }

    _highlight(sceneIdx, pairKey) {
      this._activeIdx = sceneIdx;
      for (const btn of this._flowEl.querySelectorAll('.mp-scene-btn')) {
        if (Number(btn.dataset.idx) === sceneIdx) btn.setAttribute('aria-current', 'true');
        else btn.removeAttribute('aria-current');
      }
      for (const tr of this._flowEl.querySelectorAll('.mp-trans')) {
        tr.classList.toggle('is-playing', Boolean(pairKey && tr.dataset.pair === pairKey));
      }
    }

    _scheduleBuffer(buf, startFrame, endFrame, whenSec) {
      const count = Math.max(0, endFrame - startFrame);
      if (count <= 0) return 0;
      const src = this._ctx.createBufferSource();
      src.buffer = buf;
      src.connect(this._gain);
      const offsetSec = startFrame / buf.sampleRate;
      const durSec = count / buf.sampleRate;
      src.start(whenSec, offsetSec, durSec);
      this._activeSources.push(src);
      src.onended = () => {
        const i = this._activeSources.indexOf(src);
        if (i >= 0) this._activeSources.splice(i, 1);
      };
      return durSec;
    }

    async play(startIdx = 0) {
      if (!this._plan) return;
      this.stop();
      this._ensureAudio();
      this._playing = true;
      this._playBtn.textContent = 'Stop';
      this._queuedIdx = null;
      this._emit('minstrel-state', { state: 'playing' });

      const { occurrences, treatByPair } = this._plan;
      let cursor = this._ctx.currentTime + 0.04;
      const firstOcc = occurrences[startIdx] || occurrences[0];
      const ent = treatByPair.get(`silence->${firstOcc.sceneId}`);
      let headTrim = 0;
      if (ent && ent.overlapAsset) {
        const entBuf = this._decodeAsset(ent.overlapAsset);
        cursor += this._scheduleBuffer(entBuf, 0, entBuf.length, cursor);
        headTrim = (ent.destinationTrim && ent.destinationTrim[1]) || 0;
      }
      this._stepScene(startIdx, headTrim, cursor);
    }

    _stepScene(idx, headTrim, startTimeSec) {
      if (!this._playing || !this._plan) return;
      const { occurrences, treatByPair, staySpec } = this._plan;
      const occ = occurrences[idx];
      const buf = this._decodeAsset(occ.asset);

      const delayMs = Math.max(0, (startTimeSec - this._ctx.currentTime) * 1000);
      this._timers.push(setTimeout(() => {
        if (!this._playing) return;
        this._highlight(idx, null);
        this._setStatus(`Playing ${occ.name}`);
        this._emit('minstrel-scene', {
          index: idx,
          sceneId: occ.sceneId,
          name: occ.name,
          tags: occ.tags,
          energy: occ.energy,
        });
      }, delayMs));

      if (this._stay && staySpec && staySpec.assetId === occ.asset && Array.isArray(staySpec.localFrames)) {
        const [stayStart, stayEnd] = staySpec.localFrames;
        if (stayEnd > stayStart && stayStart >= headTrim) {
          let t = startTimeSec;
          t += this._scheduleBuffer(buf, headTrim, stayEnd, t);
          const wakeMs = Math.max(10, (t - this._ctx.currentTime - 0.12) * 1000);
          this._timers.push(setTimeout(() => {
            if (!this._playing) return;
            this._stepScene(idx, stayStart, t);
          }, wakeMs));
          return;
        }
      }

      const targetIdx = this._queuedIdx !== null ? this._queuedIdx : ((idx + 1) % occurrences.length);
      this._queuedIdx = null;
      const nextOcc = occurrences[targetIdx];
      const tr = treatByPair.get(`${occ.sceneId}->${nextOcc.sceneId}`);
      const tailCut = tr && tr.sourceTrim ? (tr.sourceTrim[1] - tr.sourceTrim[0]) : 0;
      const nextHeadTrim = tr && tr.destinationTrim ? tr.destinationTrim[1] : 0;

      let t = startTimeSec;
      t += this._scheduleBuffer(buf, headTrim, Math.max(headTrim, buf.length - tailCut), t);

      if (tr && tr.overlapAsset) {
        const trBuf = this._decodeAsset(tr.overlapAsset);
        const trStart = t;
        const pairKey = `${occ.sceneId}->${nextOcc.sceneId}`;
        this._timers.push(setTimeout(() => {
          if (!this._playing) return;
          this._highlight(idx, pairKey);
          this._setStatus(`Transition: ${occ.name} → ${nextOcc.name}`);
          this._emit('minstrel-transition', { from: occ.sceneId, to: nextOcc.sceneId, asset: tr.overlapAsset });
        }, Math.max(0, (trStart - this._ctx.currentTime) * 1000)));
        t += this._scheduleBuffer(trBuf, 0, trBuf.length, t);
      }

      const scheduleAheadMs = Math.max(10, (t - this._ctx.currentTime - 0.15) * 1000);
      this._timers.push(setTimeout(() => {
        if (!this._playing) return;
        this._stepScene(targetIdx, nextHeadTrim, t);
      }, scheduleAheadMs));
    }

    stop() {
      this._playing = false;
      this._queuedIdx = null;
      for (const timer of this._timers) clearTimeout(timer);
      this._timers.length = 0;
      for (const src of this._activeSources) {
        try { src.stop(); } catch {}
      }
      this._activeSources.length = 0;
      if (this._playBtn) this._playBtn.textContent = 'Play';
      if (this._flowEl) this._highlight(-1, null);
      if (this._plan) this._setStatus('Stopped.');
      this._emit('minstrel-state', { state: 'stopped' });
    }

    setStay(active) {
      this._stay = Boolean(active);
      if (this._stayBtn) this._stayBtn.setAttribute('aria-pressed', this._stay ? 'true' : 'false');
    }

    setVolume(val) {
      this._volume = Math.max(0, Math.min(1, Number(val) || 0));
      if (this._gain && this._ctx) {
        this._gain.gain.setValueAtTime(this._volume, this._ctx.currentTime);
      }
    }

    jumpToIndex(idx) {
      if (!this._plan) return false;
      const clamped = Math.max(0, Math.min(this._plan.occurrences.length - 1, idx));
      if (!this._playing) {
        void this.play(clamped);
        return true;
      }
      this._queuedIdx = clamped;
      const target = this._plan.occurrences[clamped];
      this._setStatus(`Queued ${target.name} at next seam…`);
      return true;
    }

    jumpToScene(idOrName) {
      if (!this._plan) return false;
      const needle = String(idOrName || '').trim().toLowerCase();
      const idx = this._plan.occurrences.findIndex(
        (o) => o.sceneId.toLowerCase() === needle || o.name.toLowerCase() === needle
      );
      return idx >= 0 ? this.jumpToIndex(idx) : false;
    }

    jumpToTag(tag) {
      if (!this._plan) return false;
      const needle = String(tag || '').trim().toLowerCase();
      const idx = this._plan.occurrences.findIndex(
        (o) => o.tags.some((t) => String(t).toLowerCase() === needle)
      );
      return idx >= 0 ? this.jumpToIndex(idx) : false;
    }
  }

  window.customElements.define('minstrel-player', MinstrelPlayerElement);
})();

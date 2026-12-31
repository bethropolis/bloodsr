// Tiny GPU buffer pool: reuses same-usage buffers across tiles and frames.

export interface PooledBuffer {
  buffer: any;
  size: number;
  usage: number;
}

function alignUp(v: number, a: number): number {
  return Math.ceil(v / a) * a;
}

export class BufferPool {
  private free = new Map<number, PooledBuffer[]>();
  private allocated = new Set<PooledBuffer>();

  acquire(device: any, size: number, usage: number, label = "pooled"): PooledBuffer {
    // Storage/uniform/copy sizes are kept 256-byte aligned; this satisfies the
    // strictest minUniformBufferOffsetAlignment and keeps reuse cheap.
    const need = Math.max(4, alignUp(size, 256));
    const list = this.free.get(usage);
    if (list) {
      for (let i = 0; i < list.length; i++) {
        const cand = list[i];
        if (cand.size >= need && cand.size <= need * 2) {
          list.splice(i, 1);
          return cand;
        }
      }
    }
    const buffer = device.createBuffer({
      label: `${label}:${need}`,
      size: need,
      usage,
    });
    const entry = { buffer, size: need, usage };
    this.allocated.add(entry);
    return entry;
  }

  release(entry: PooledBuffer): void {
    let list = this.free.get(entry.usage);
    if (!list) {
      list = [];
      this.free.set(entry.usage, list);
    }
    list.push(entry);
  }

  destroyAll(): void {
    for (const entry of this.allocated) {
      try { entry.buffer.destroy(); } catch { /* device may already be gone */ }
    }
    this.allocated.clear();
    this.free.clear();
  }
}

export function alignUp256(v: number): number {
  return alignUp(v, 256);
}

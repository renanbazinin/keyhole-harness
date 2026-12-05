import { LineIndex } from "../core/text-utils.js";
import type { DocumentMeta, DocumentStore, StoredDocument } from "./types.js";

/** In-memory `DocumentStore` with pre-indexed `LineIndex` for O(1) line-range reads. */
export class MemoryDocumentStore implements DocumentStore {
  private readonly docs = new Map<string, { doc: StoredDocument; index: LineIndex }>();

  async put(document: StoredDocument): Promise<void> {
    const starts = document.lineStarts ? Uint32Array.from(document.lineStarts) : undefined;
    const index = new LineIndex(document.text, starts);
    this.docs.set(document.meta.id, {
      doc: {
        meta: document.meta,
        text: document.text,
        lineStarts: document.lineStarts ?? Array.from(index.starts),
      },
      index,
    });
  }

  async get(id: string): Promise<StoredDocument | undefined> {
    return this.docs.get(id)?.doc;
  }

  async getMeta(id: string): Promise<DocumentMeta | undefined> {
    return this.docs.get(id)?.doc.meta;
  }

  async readLines(id: string, startLine: number, endLine: number): Promise<string[]> {
    const entry = this.docs.get(id);
    if (!entry) return [];
    const { index } = entry;
    if (index.lineCount === 0) return [];
    const from = Math.max(1, Math.trunc(startLine));
    const to = Math.min(index.lineCount, Math.trunc(endLine));
    if (to < from) return [];
    const out: string[] = [];
    for (let line = from; line <= to; line++) {
      out.push(index.line(line));
    }
    return out;
  }

  async list(): Promise<DocumentMeta[]> {
    return [...this.docs.values()].map((entry) => entry.doc.meta);
  }

  async delete(id: string): Promise<boolean> {
    return this.docs.delete(id);
  }

  async clear(): Promise<void> {
    this.docs.clear();
  }
}

const DB_VERSION = 1;
const STORE_META = "meta";
const STORE_DOCS = "docs";

/**
 * Browser IndexedDB-backed `DocumentStore` with an LRU line-index cache for fast line-range reads,
 * and automatic safe fallback to `MemoryDocumentStore` when `indexedDB` is unavailable (Node/Vitest).
 */
export class IndexedDbDocumentStore implements DocumentStore {
  private readonly fallback = new MemoryDocumentStore();
  private readonly useFallback: boolean;
  private dbPromise: Promise<IDBDatabase> | undefined;
  private readonly cache = new Map<string, { doc: StoredDocument; index: LineIndex }>();

  constructor(private readonly dbName = "tiny-harness-documents") {
    this.useFallback = typeof indexedDB === "undefined" || indexedDB === null;
  }

  private openDb(): Promise<IDBDatabase> {
    if (this.dbPromise) return this.dbPromise;
    this.dbPromise = new Promise<IDBDatabase>((resolve, reject) => {
      const request = indexedDB.open(this.dbName, DB_VERSION);
      request.onupgradeneeded = () => {
        const db = request.result;
        if (!db.objectStoreNames.contains(STORE_META)) {
          db.createObjectStore(STORE_META, { keyPath: "id" });
        }
        if (!db.objectStoreNames.contains(STORE_DOCS)) {
          db.createObjectStore(STORE_DOCS, { keyPath: "id" });
        }
      };
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error ?? new Error("Failed to open IndexedDB"));
    });
    return this.dbPromise;
  }

  private cacheDoc(doc: StoredDocument): { doc: StoredDocument; index: LineIndex } {
    const starts = doc.lineStarts ? Uint32Array.from(doc.lineStarts) : undefined;
    const index = new LineIndex(doc.text, starts);
    const entry = {
      doc: { ...doc, lineStarts: doc.lineStarts ?? Array.from(index.starts) },
      index,
    };
    if (this.cache.size >= 16) {
      const oldest = this.cache.keys().next().value;
      if (oldest !== undefined) this.cache.delete(oldest);
    }
    this.cache.set(doc.meta.id, entry);
    return entry;
  }

  async put(document: StoredDocument): Promise<void> {
    if (this.useFallback) return this.fallback.put(document);
    const cached = this.cacheDoc(document);
    try {
      const db = await this.openDb();
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction([STORE_META, STORE_DOCS], "readwrite");
        tx.objectStore(STORE_META).put(cached.doc.meta);
        tx.objectStore(STORE_DOCS).put({
          id: cached.doc.meta.id,
          meta: cached.doc.meta,
          text: cached.doc.text,
          lineStarts: cached.doc.lineStarts,
        });
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error ?? new Error("IndexedDB write failed"));
        // A full quota aborts the transaction at commit without an "error" event: settle here too.
        tx.onabort = () => reject(tx.error ?? new Error("IndexedDB write aborted"));
      });
    } catch (err) {
      // Not stored: do not serve it from the line cache either.
      if (this.cache.get(cached.doc.meta.id) === cached) this.cache.delete(cached.doc.meta.id);
      throw err;
    }
  }

  async get(id: string): Promise<StoredDocument | undefined> {
    if (this.useFallback) return this.fallback.get(id);
    const hit = this.cache.get(id);
    if (hit) return hit.doc;
    const db = await this.openDb();
    const record = await new Promise<
      { id: string; meta: DocumentMeta; text: string; lineStarts?: number[] } | undefined
    >((resolve, reject) => {
      const tx = db.transaction(STORE_DOCS, "readonly");
      const req = tx.objectStore(STORE_DOCS).get(id);
      req.onsuccess = () => resolve(req.result as { id: string; meta: DocumentMeta; text: string; lineStarts?: number[] } | undefined);
      req.onerror = () => reject(req.error ?? new Error("IndexedDB read failed"));
    });
    if (!record) return undefined;
    const doc: StoredDocument = {
      meta: record.meta,
      text: record.text,
      lineStarts: record.lineStarts,
    };
    this.cacheDoc(doc);
    return doc;
  }

  async getMeta(id: string): Promise<DocumentMeta | undefined> {
    if (this.useFallback) return this.fallback.getMeta(id);
    const hit = this.cache.get(id);
    if (hit) return hit.doc.meta;
    const db = await this.openDb();
    return new Promise<DocumentMeta | undefined>((resolve, reject) => {
      const tx = db.transaction(STORE_META, "readonly");
      const req = tx.objectStore(STORE_META).get(id);
      req.onsuccess = () => resolve(req.result as DocumentMeta | undefined);
      req.onerror = () => reject(req.error ?? new Error("IndexedDB getMeta failed"));
    });
  }

  async readLines(id: string, startLine: number, endLine: number): Promise<string[]> {
    if (this.useFallback) return this.fallback.readLines(id, startLine, endLine);
    let entry = this.cache.get(id);
    if (!entry) {
      const doc = await this.get(id);
      if (!doc) return [];
      entry = this.cache.get(id) ?? this.cacheDoc(doc);
    }
    const { index } = entry;
    if (index.lineCount === 0) return [];
    const from = Math.max(1, Math.trunc(startLine));
    const to = Math.min(index.lineCount, Math.trunc(endLine));
    if (to < from) return [];
    const out: string[] = [];
    for (let line = from; line <= to; line++) {
      out.push(index.line(line));
    }
    return out;
  }

  async list(): Promise<DocumentMeta[]> {
    if (this.useFallback) return this.fallback.list();
    const db = await this.openDb();
    return new Promise<DocumentMeta[]>((resolve, reject) => {
      const tx = db.transaction(STORE_META, "readonly");
      const req = tx.objectStore(STORE_META).getAll();
      req.onsuccess = () => resolve((req.result as DocumentMeta[]) ?? []);
      req.onerror = () => reject(req.error ?? new Error("IndexedDB list failed"));
    });
  }

  async delete(id: string): Promise<boolean> {
    if (this.useFallback) return this.fallback.delete(id);
    this.cache.delete(id);
    const existing = await this.getMeta(id);
    if (!existing) return false;
    const db = await this.openDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction([STORE_META, STORE_DOCS], "readwrite");
      tx.objectStore(STORE_META).delete(id);
      tx.objectStore(STORE_DOCS).delete(id);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error("IndexedDB delete failed"));
      tx.onabort = () => reject(tx.error ?? new Error("IndexedDB delete aborted"));
    });
    return true;
  }

  async clear(): Promise<void> {
    if (this.useFallback) return this.fallback.clear();
    this.cache.clear();
    const db = await this.openDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction([STORE_META, STORE_DOCS], "readwrite");
      tx.objectStore(STORE_META).clear();
      tx.objectStore(STORE_DOCS).clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error("IndexedDB clear failed"));
      tx.onabort = () => reject(tx.error ?? new Error("IndexedDB clear aborted"));
    });
  }
}

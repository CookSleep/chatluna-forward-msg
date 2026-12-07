var __create = Object.create;
var __defProp = Object.defineProperty;
var __getOwnPropDesc = Object.getOwnPropertyDescriptor;
var __getOwnPropNames = Object.getOwnPropertyNames;
var __getProtoOf = Object.getPrototypeOf;
var __hasOwnProp = Object.prototype.hasOwnProperty;
var __name = (target, value) => __defProp(target, "name", { value, configurable: true });
var __export = (target, all) => {
  for (var name2 in all)
    __defProp(target, name2, { get: all[name2], enumerable: true });
};
var __copyProps = (to, from, except, desc) => {
  if (from && typeof from === "object" || typeof from === "function") {
    for (let key of __getOwnPropNames(from))
      if (!__hasOwnProp.call(to, key) && key !== except)
        __defProp(to, key, { get: () => from[key], enumerable: !(desc = __getOwnPropDesc(from, key)) || desc.enumerable });
  }
  return to;
};
var __toESM = (mod, isNodeMode, target) => (target = mod != null ? __create(__getProtoOf(mod)) : {}, __copyProps(
  // If the importer is in node compatibility mode or this is not an ESM
  // file that has been converted to a CommonJS file using a Babel-
  // compatible transform (i.e. "__esModule" has not been set), then set
  // "default" to the CommonJS "module.exports" for node compatibility.
  isNodeMode || !mod || !mod.__esModule ? __defProp(target, "default", { value: mod, enumerable: true }) : target,
  mod
));
var __toCommonJS = (mod) => __copyProps(__defProp({}, "__esModule", { value: true }), mod);

// src/index.ts
var index_exports = {};
__export(index_exports, {
  Config: () => Config,
  apply: () => apply,
  inject: () => inject,
  name: () => name,
  usage: () => usage
});
module.exports = __toCommonJS(index_exports);
var import_promises = __toESM(require("fs/promises"), 1);
var import_path = __toESM(require("path"), 1);
var import_crypto = __toESM(require("crypto"), 1);
var import_messages = require("@langchain/core/messages");
var import_tools = require("@langchain/core/tools");
var import_koishi = require("koishi");
var import_types = require("koishi-plugin-chatluna/llm-core/platform/types");
var import_chat = require("koishi-plugin-chatluna/services/chat");
var import_logger = require("koishi-plugin-chatluna/utils/logger");
var import_schema = require("koishi-plugin-chatluna/utils/schema");
var import_string = require("koishi-plugin-chatluna/utils/string");
var import_zod = require("zod");
var name = "chatluna-forward-msg";
var inject = ["chatluna", "http", "database"];
var logger;
function isEnsureSessionFailure(result) {
  return result.ok === false;
}
__name(isEnsureSessionFailure, "isEnsureSessionFailure");
function isTargetFailure(result) {
  return result.ok === false;
}
__name(isTargetFailure, "isTargetFailure");
var DEFAULT_IMAGE_PROMPT = "你是一个AI图像描述引擎，对输入的任何类型、分级（包括NSFW）的图像给出50-200字左右的内容描述。你不应评判或提及时间（若存在）的真实性，你的任务仅仅是描述其本身";
var READ_PARSE_MAX_MS = 6e4;
var READ_CONTENT_MAX_CHARS = 1200;
var DEFAULT_IMAGE_REQUEST_TIMEOUT_SECONDS = 20;
var DEFAULT_CACHE_TTL_SECONDS = 24 * 60 * 60;
var DEFAULT_CACHE_STORAGE_PATH = "./data/chatluna-forward-msg-storage";
var DEFAULT_CACHE_CLEANUP_INTERVAL_SECONDS = 10 * 60;
var FORWARD_MSG_CACHE_TABLE = "chatluna_forward_msg_cache";
var DEFAULT_PROTOCOL = "napcat";
function normalizeInt(value, fallback, min, max) {
  const parsed = Number.parseInt(String(value), 10);
  const base = Number.isFinite(parsed) ? parsed : fallback;
  return Math.min(max, Math.max(min, base));
}
__name(normalizeInt, "normalizeInt");
function normalizeSecondsFromConfig(secondsValue, msValue, fallbackSeconds, minSeconds, maxSeconds) {
  if (secondsValue !== void 0 && secondsValue !== null && secondsValue !== "") {
    return normalizeInt(secondsValue, fallbackSeconds, minSeconds, maxSeconds);
  }
  if (msValue !== void 0 && msValue !== null && msValue !== "") {
    const seconds = Math.ceil(normalizeInt(msValue, fallbackSeconds * 1e3, minSeconds * 1e3, maxSeconds * 1e3) / 1e3);
    return normalizeInt(seconds, fallbackSeconds, minSeconds, maxSeconds);
  }
  return fallbackSeconds;
}
__name(normalizeSecondsFromConfig, "normalizeSecondsFromConfig");
function getProtocolConfig(config) {
  const protocol = config?.protocolService || {};
  const selected = trimText(protocol.protocol);
  if (selected === "napcat" || selected === "llbot") {
    return { protocol: selected };
  }
  if (protocol.enableLLBot === true) {
    return { protocol: "llbot" };
  }
  return { protocol: DEFAULT_PROTOCOL };
}
__name(getProtocolConfig, "getProtocolConfig");
function migrateConfig(config) {
  const protocol = config.protocolService || {};
  const selected = trimText(protocol.protocol);
  let modified = false;
  if (selected !== "napcat" && selected !== "llbot") {
    protocol.protocol = protocol.enableLLBot === true ? "llbot" : DEFAULT_PROTOCOL;
    modified = true;
  }
  if (protocol.enableNapcat != null) {
    delete protocol.enableNapcat;
    modified = true;
  }
  if (protocol.enableLLBot != null) {
    delete protocol.enableLLBot;
    modified = true;
  }
  config.protocolService = protocol;
  return modified;
}
__name(migrateConfig, "migrateConfig");
async function writeMigratedConfig(ctx, config) {
  const runtimeCtx = ctx;
  if (!runtimeCtx.scope?.config || !runtimeCtx.loader?.writeConfig) return;
  Object.assign(runtimeCtx.scope.config, config);
  await runtimeCtx.loader.writeConfig();
}
__name(writeMigratedConfig, "writeMigratedConfig");
function validateProtocolSelection(config) {
  const protocolConfig = getProtocolConfig(config);
  if (protocolConfig.protocol !== "napcat" && protocolConfig.protocol !== "llbot") {
    return {
      ok: false,
      error: "protocolService 配置错误：请选择 NapCat 或 LLBot 协议。"
    };
  }
  return { ok: true, protocol: protocolConfig.protocol };
}
__name(validateProtocolSelection, "validateProtocolSelection");
function getReadToolConfig(config) {
  const tool = config?.readTool || {};
  return {
    enable: tool.enable !== false,
    name: trimText(tool.name) || "read_forward_msg",
    description: trimText(tool.description) || "读取 OneBot 合并转发消息内容。支持递归解析嵌套合并转发，提取文本、图片、视频与文件，并可调用多模态模型生成图片描述。",
    maxParseDepth: normalizeInt(tool.maxParseDepth ?? config?.maxParseDepth, 3, 1, 8),
    describeImageInRead: (tool.describeImageInRead ?? config?.describeImageInRead) !== false
  };
}
__name(getReadToolConfig, "getReadToolConfig");
function getSendToolConfig(config) {
  const tool = config?.sendTool || {};
  return {
    enable: tool.enable !== false,
    name: trimText(tool.name) || "send_forward_msg",
    description: trimText(tool.description) || "以 Bot 自身身份发送合并转发消息，支持文本和图片 URL。未指定目标时默认发送到当前会话（群聊自动使用当前群号，私聊自动使用当前用户）。",
    botDisplayName: trimText(tool.botDisplayName ?? config?.botDisplayName)
  };
}
__name(getSendToolConfig, "getSendToolConfig");
function getFakeToolConfig(config) {
  const tool = config?.fakeTool || {};
  return {
    enable: tool.enable !== false,
    name: trimText(tool.name) || "send_fake_msg",
    description: trimText(tool.description) || "以任意 senderId/senderName 伪造消息节点发送合并转发，支持文本和图片 URL。未指定目标时默认发送到当前会话（群聊自动使用当前群号，私聊自动使用当前用户）。"
  };
}
__name(getFakeToolConfig, "getFakeToolConfig");
function getDescribeImageToolConfig(config) {
  const tool = config?.describeImageTool || {};
  return {
    enable: tool.enable !== false,
    name: trimText(tool.name) || "describe_image_by_url",
    description: trimText(tool.description) || "对指定 URL 图片生成图像描述。可传入 requirement（描述要求），系统会把该要求追加到图片描述提示词末尾。"
  };
}
__name(getDescribeImageToolConfig, "getDescribeImageToolConfig");
function getImageServiceConfig(config) {
  const image = config?.imageService || {};
  const requestTimeoutSeconds = normalizeSecondsFromConfig(
    image.requestTimeoutSeconds ?? config?.requestTimeoutSeconds,
    image.requestTimeoutMs ?? config?.requestTimeoutMs,
    DEFAULT_IMAGE_REQUEST_TIMEOUT_SECONDS,
    1,
    120
  );
  return {
    model: trimText(image.model ?? config?.imageModel) || "无",
    prompt: trimText(image.prompt ?? config?.imagePrompt) || DEFAULT_IMAGE_PROMPT,
    skipSticker: image.skipSticker !== false,
    taskConcurrency: normalizeInt(image.taskConcurrency ?? config?.imageTaskConcurrency, 20, 1, 100),
    requestTimeoutSeconds,
    requestTimeoutMs: requestTimeoutSeconds * 1e3
  };
}
__name(getImageServiceConfig, "getImageServiceConfig");
function getCacheServiceConfig(config) {
  const cache = config?.cacheService || {};
  const ttlSeconds = normalizeSecondsFromConfig(
    cache.ttlSeconds,
    cache.ttlMs,
    DEFAULT_CACHE_TTL_SECONDS,
    60,
    30 * 24 * 60 * 60
  );
  const cleanupIntervalSeconds = normalizeSecondsFromConfig(
    cache.cleanupIntervalSeconds,
    cache.cleanupIntervalMs,
    DEFAULT_CACHE_CLEANUP_INTERVAL_SECONDS,
    60,
    24 * 60 * 60
  );
  return {
    enable: cache.enable !== false,
    ttlSeconds,
    ttlMs: ttlSeconds * 1e3,
    storagePath: trimText(cache.storagePath) || DEFAULT_CACHE_STORAGE_PATH,
    cleanupIntervalSeconds,
    cleanupIntervalMs: cleanupIntervalSeconds * 1e3
  };
}
__name(getCacheServiceConfig, "getCacheServiceConfig");
var ForwardMsgCacheService = class {
  static {
    __name(this, "ForwardMsgCacheService");
  }
  ctx;
  config;
  initialized;
  cleanupRunning;
  lastCleanupAt;
  constructor(ctx, config) {
    this.ctx = ctx;
    this.config = config;
    this.initialized = false;
    this.cleanupRunning = false;
    this.lastCleanupAt = 0;
  }
  async init() {
    this.initialized = true;
    await this.cleanupExpired();
  }
  async ensureReady() {
    if (this.initialized) return;
    await this.init();
  }
  async get(key) {
    const cacheConfig = getCacheServiceConfig(this.config);
    if (!cacheConfig.enable) return null;
    const normalizedKey = trimText(key);
    if (!normalizedKey) return null;
    await this.ensureReady();
    await this.maybeCleanup();
    const rows = await this.ctx.database.get(
      FORWARD_MSG_CACHE_TABLE,
      { key: normalizedKey },
      ["key", "payload", "expiresAt"]
    );
    const row = rows[0];
    if (!row) return null;
    const expiresAtMs = Date.parse(String(row.expiresAt));
    if (!Number.isFinite(expiresAtMs) || expiresAtMs <= Date.now()) {
      await this.ctx.database.remove(FORWARD_MSG_CACHE_TABLE, { key: normalizedKey });
      return null;
    }
    return row.payload;
  }
  async set(key, payload) {
    const cacheConfig = getCacheServiceConfig(this.config);
    if (!cacheConfig.enable) return;
    const normalizedKey = trimText(key);
    if (!normalizedKey) return;
    await this.ensureReady();
    await this.maybeCleanup();
    const now = /* @__PURE__ */ new Date();
    const expiresAt = new Date(now.getTime() + cacheConfig.ttlMs);
    const record = {
      key: normalizedKey,
      payload,
      createdAt: now,
      expiresAt
    };
    await this.ctx.database.upsert(FORWARD_MSG_CACHE_TABLE, [record], ["key"]);
  }
  async maybeCleanup() {
    const cacheConfig = getCacheServiceConfig(this.config);
    const now = Date.now();
    if (now - this.lastCleanupAt < cacheConfig.cleanupIntervalMs) return;
    this.lastCleanupAt = now;
    await this.cleanupExpired();
  }
  async cleanupExpired() {
    if (this.cleanupRunning) return;
    this.cleanupRunning = true;
    try {
      await this.ensureReady();
      await this.ctx.database.remove(FORWARD_MSG_CACHE_TABLE, {
        expiresAt: { $lte: /* @__PURE__ */ new Date() }
      });
    } finally {
      this.cleanupRunning = false;
    }
  }
};
function buildReadCacheKey({ messageId, maxDepth, describeImageInRead, skipSticker }) {
  return `v3:${trimText(messageId)}:depth=${maxDepth}:img=${describeImageInRead ? 1 : 0}:skipSticker=${skipSticker ? 1 : 0}`;
}
__name(buildReadCacheKey, "buildReadCacheKey");
function sha256Hex(input) {
  return import_crypto.default.createHash("sha256").update(input).digest("hex");
}
__name(sha256Hex, "sha256Hex");
function buildImageDescriptionCacheKey({ imageHash, imagePrompt, modelName }) {
  return `image-desc:v1:model=${sha256Hex(modelName || "none")}:prompt=${sha256Hex(imagePrompt)}:hash=${imageHash}`;
}
__name(buildImageDescriptionCacheKey, "buildImageDescriptionCacheKey");
function apply(ctx, config) {
  logger = (0, import_logger.createLogger)(ctx, name);
  const configMigrated = migrateConfig(config);
  ctx.model.extend(FORWARD_MSG_CACHE_TABLE, {
    key: "string",
    payload: "json",
    createdAt: "timestamp",
    expiresAt: "timestamp"
  }, {
    primary: "key",
    indexes: ["expiresAt"]
  });
  const plugin = new import_chat.ChatLunaPlugin(ctx, config, "forward-msg", false);
  const cacheService = new ForwardMsgCacheService(ctx, config);
  let imageModelRef;
  let imageModelName = "";
  async function ensureImageModelRef() {
    const target = resolveModelName(ctx, config);
    if (!target) return void 0;
    if (imageModelRef && imageModelName === target) {
      return imageModelRef;
    }
    try {
      imageModelRef = await ctx.chatluna.createChatModel(target);
      imageModelName = target;
      return imageModelRef;
    } catch (error) {
      logger.warn("加载图片模型失败: %s", getErrorMessage(error));
      return void 0;
    }
  }
  __name(ensureImageModelRef, "ensureImageModelRef");
  ctx.on("ready", async () => {
    if (configMigrated) {
      await writeMigratedConfig(ctx, config);
      logger.info("已迁移协议配置到 protocolService.protocol");
    }
    const protocolCheck = validateProtocolSelection(config);
    if ("error" in protocolCheck) {
      throw new Error(protocolCheck.error);
    }
    logger.info("协议已启用：%s", protocolCheck.protocol);
    const cacheConfig = getCacheServiceConfig(config);
    const storagePath = import_path.default.resolve(process.cwd(), cacheConfig.storagePath);
    try {
      const stat = await import_promises.default.stat(storagePath);
      if (stat.isDirectory()) {
        await import_promises.default.rm(storagePath, { recursive: true, force: true });
        logger.info("已删除旧版缓存目录: %s", storagePath);
      }
    } catch {
    }
    await cacheService.init();
    (0, import_schema.modelSchema)(ctx);
    await ensureImageModelRef();
    const readTool = getReadToolConfig(config);
    const sendTool = getSendToolConfig(config);
    const fakeTool = getFakeToolConfig(config);
    const describeImageTool = getDescribeImageToolConfig(config);
    if (readTool.enable) {
      const tool = new ReadForwardMsgTool({ ctx, config, ensureImageModelRef, cacheService });
      plugin.registerTool(readTool.name, {
        description: tool.description,
        selector() {
          return true;
        },
        createTool() {
          return new ReadForwardMsgTool({ ctx, config, ensureImageModelRef, cacheService });
        },
        meta: {
          source: "extension",
          group: "forward-msg",
          tags: ["forward-msg"],
          defaultAvailability: {
            enabled: true,
            main: true,
            chatluna: true,
            characterScope: "all"
          }
        }
      });
    }
    if (sendTool.enable) {
      const tool = new SendForwardMsgTool({ ctx, config });
      plugin.registerTool(sendTool.name, {
        description: tool.description,
        selector() {
          return true;
        },
        createTool() {
          return new SendForwardMsgTool({ ctx, config });
        },
        meta: {
          source: "extension",
          group: "forward-msg",
          tags: ["forward-msg"],
          defaultAvailability: {
            enabled: true,
            main: true,
            chatluna: true,
            characterScope: "all"
          }
        }
      });
    }
    if (fakeTool.enable) {
      const tool = new SendFakeMsgTool({ ctx, config });
      plugin.registerTool(fakeTool.name, {
        description: tool.description,
        selector() {
          return true;
        },
        createTool() {
          return new SendFakeMsgTool({ ctx, config });
        },
        meta: {
          source: "extension",
          group: "forward-msg",
          tags: ["forward-msg"],
          defaultAvailability: {
            enabled: true,
            main: true,
            chatluna: true,
            characterScope: "all"
          }
        }
      });
    }
    if (describeImageTool.enable) {
      const tool = new DescribeImageByUrlTool({ ctx, config, ensureImageModelRef, cacheService });
      plugin.registerTool(describeImageTool.name, {
        description: tool.description,
        selector() {
          return true;
        },
        createTool() {
          return new DescribeImageByUrlTool({ ctx, config, ensureImageModelRef, cacheService });
        },
        meta: {
          source: "extension",
          group: "forward-msg",
          tags: ["forward-msg"],
          defaultAvailability: {
            enabled: true,
            main: true,
            chatluna: true,
            characterScope: "all"
          }
        }
      });
    }
  });
  if (typeof ctx.chatluna?.messageTransformer?.intercept === "function") {
    const messageTransformer = ctx.chatluna.messageTransformer;
    ctx.effect(
      () => messageTransformer.intercept("json", async (session, element, message) => {
        if (session?.platform !== "onebot") return false;
        const card = parseMultiMsgCard(element);
        if (!card) return false;
        const content = [];
        if (card.resid) {
          const kwargs = message.additional_kwargs ??= {};
          const oldIds = Array.isArray(kwargs.forwardMessageIds) ? kwargs.forwardMessageIds.filter((id) => typeof id === "string") : [];
          if (oldIds.includes(card.resid)) return true;
          kwargs.forwardMessageIds = [.../* @__PURE__ */ new Set([...oldIds, card.resid])];
          content.push((0, import_koishi.h)("forward", { id: card.resid }).toString());
        }
        if (card.news.length) content.push(["[聊天记录预览]", ...card.news].join("\n"));
        if (card.summary) content.push(`[summary] ${card.summary}`);
        if (!content.length) return false;
        appendMessageText(message, content.join("\n"));
        return true;
      })
    );
  }
}
__name(apply, "apply");
function resolveModelName(ctx, config) {
  const imageConfig = getImageServiceConfig(config);
  if (imageConfig.model && imageConfig.model !== "无") {
    return imageConfig.model;
  }
  const allModels = ctx.chatluna.platform.listAllModels(import_types.ModelType.llm).value || [];
  const imageModel = allModels.find(
    (model) => Array.isArray(model.capabilities) && model.capabilities.includes(import_types.ModelCapabilities.ImageInput)
  );
  if (!imageModel) return "";
  return `${imageModel.platform}/${imageModel.name}`;
}
__name(resolveModelName, "resolveModelName");
function getSessionFromRunnable(runnable) {
  return runnable?.configurable?.session;
}
__name(getSessionFromRunnable, "getSessionFromRunnable");
function ensureOnebotSession(runnable, config) {
  const protocolCheck = validateProtocolSelection(config);
  if ("error" in protocolCheck) {
    return { ok: false, error: protocolCheck.error };
  }
  const session = getSessionFromRunnable(runnable);
  if (!session) {
    return { ok: false, error: "No session context available." };
  }
  if (session.platform !== "onebot") {
    return { ok: false, error: `当前协议为 ${protocolCheck.protocol}，仅支持 OneBot 会话。` };
  }
  const internal = session.bot?.internal;
  if (!internal) {
    return { ok: false, error: "Missing OneBot internal API handle." };
  }
  return { ok: true, session, internal };
}
__name(ensureOnebotSession, "ensureOnebotSession");
async function callApi(internal, action, params) {
  if (typeof internal._get === "function") {
    return await internal._get(action, params);
  }
  if (typeof internal.request === "function") {
    return await internal.request(action, params);
  }
  if (typeof internal.callAction === "function") {
    return await internal.callAction(action, params);
  }
  if (typeof internal.sendAction === "function") {
    return await internal.sendAction(action, params);
  }
  throw new Error(`OneBot internal API does not support action: ${action}`);
}
__name(callApi, "callApi");
function parseMimeFromDataUrl(dataUrl) {
  const matched = /^data:([^;,]+)(?:;[^,]*)?;base64,/i.exec(dataUrl || "");
  return trimText(matched?.[1]).toLowerCase();
}
__name(parseMimeFromDataUrl, "parseMimeFromDataUrl");
function isBase64DataUrl(value) {
  return /^data:[^;,]+(?:;[^,]*)?;base64,/i.test(trimText(value));
}
__name(isBase64DataUrl, "isBase64DataUrl");
function estimateBase64DataUrlBytes(dataUrl) {
  const text = trimText(dataUrl);
  const commaIndex = text.indexOf(",");
  if (commaIndex < 0) return 0;
  const payload = text.slice(commaIndex + 1).replace(/\s/g, "");
  if (!payload) return 0;
  const padding = payload.endsWith("==") ? 2 : payload.endsWith("=") ? 1 : 0;
  return Math.max(0, Math.floor(payload.length * 3 / 4) - padding);
}
__name(estimateBase64DataUrlBytes, "estimateBase64DataUrlBytes");
function renderBase64UrlTag(dataUrl, kind = "base64-url") {
  const mime = parseMimeFromDataUrl(dataUrl) || "unknown";
  const bytes = estimateBase64DataUrlBytes(dataUrl);
  return `[${kind}:base64:${mime}${bytes ? `:${bytes}B` : ""}]`;
}
__name(renderBase64UrlTag, "renderBase64UrlTag");
function sanitizeBase64Urls(value) {
  const text = trimText(value);
  if (!text) return "";
  return text.replace(
    /data:[a-z0-9][a-z0-9.+-]*\/[a-z0-9][a-z0-9.+-]*(?:;[a-z0-9.+-]+=[^,;]*)*;base64,[a-z0-9+/=_-]+/ig,
    (matched) => renderBase64UrlTag(matched)
  );
}
__name(sanitizeBase64Urls, "sanitizeBase64Urls");
function getErrorMessage(error) {
  return sanitizeBase64Urls(error?.message || String(error));
}
__name(getErrorMessage, "getErrorMessage");
function formatErrorForLog(error) {
  const name2 = trimText(error?.name) || "Error";
  const code = trimText(error?.code || error?.cause?.code || error?.errno);
  const status = trimText(error?.response?.status || error?.status);
  const message = getErrorMessage(error);
  return [name2, code ? `code=${code}` : "", status ? `status=${status}` : "", message].filter(Boolean).join(", ");
}
__name(formatErrorForLog, "formatErrorForLog");
function classifyImageError(error) {
  const status = error?.response?.status || error?.status;
  const code = trimText(error?.code || error?.cause?.code || error?.errno);
  const message = trimText(error?.message || error?.cause?.message || "");
  if (status) return `http_${status}`;
  if (code === "ETIMEDOUT" || code === "UND_ERR_CONNECT_TIMEOUT" || /timeout|timed out/i.test(message)) {
    return "timeout";
  }
  if (code === "EAI_AGAIN" || code === "ENOTFOUND" || /getaddrinfo/i.test(message)) {
    return "dns";
  }
  if (code === "ECONNRESET" || code === "ECONNREFUSED") return "network";
  if (/abort/i.test(message)) return "aborted";
  if (code) return `code_${code}`;
  return "unknown";
}
__name(classifyImageError, "classifyImageError");
function maskLongUrl(url) {
  const text = trimText(url);
  if (!text) return "";
  if (isBase64DataUrl(text)) return renderBase64UrlTag(text);
  return text.length > 160 ? `${text.slice(0, 157)}...` : text;
}
__name(maskLongUrl, "maskLongUrl");
function isHttpOrHttpsUrl(url) {
  const text = trimText(url);
  if (!text) return false;
  try {
    const parsed = new URL(text);
    return parsed.protocol === "http:" || parsed.protocol === "https:";
  } catch {
    return false;
  }
}
__name(isHttpOrHttpsUrl, "isHttpOrHttpsUrl");
function extractImageIdentityHash(data) {
  const candidates = [
    data?.hash,
    data?.sha256,
    data?.sha1,
    data?.md5,
    data?.file,
    data?.file_id
  ];
  for (const candidate of candidates) {
    const text = trimText(candidate).toLowerCase();
    if (!text) continue;
    const matched = /\b([a-f0-9]{32}|[a-f0-9]{40}|[a-f0-9]{64})\b/i.exec(text);
    if (matched?.[1]) return matched[1].toLowerCase();
  }
  return "";
}
__name(extractImageIdentityHash, "extractImageIdentityHash");
async function readImageAsDataUrlWithMeta(ctx, url, timeout) {
  if (!url || typeof url !== "string") {
    throw new Error("Invalid image url.");
  }
  const trimmed = url.trim();
  if (!trimmed) {
    throw new Error("Invalid image url.");
  }
  if (!isHttpOrHttpsUrl(trimmed)) {
    throw new Error("Invalid image url protocol. Only http/https is allowed.");
  }
  let response;
  try {
    response = await ctx.http(trimmed, {
      method: "get",
      responseType: "arraybuffer",
      timeout,
      headers: {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
      }
    });
  } catch (error) {
    const reason = classifyImageError(error);
    logger.warn(
      "image download failed, reason=%s, timeoutMs=%d, url=%s, message=%s",
      reason,
      timeout,
      maskLongUrl(trimmed),
      getErrorMessage(error)
    );
    throw error;
  }
  const buffer = Buffer.from(response.data);
  const mime = (0, import_string.getImageType)(buffer) || "image/jpeg";
  return {
    dataUrl: `data:${mime};base64,${buffer.toString("base64")}`,
    mime: trimText(mime).toLowerCase(),
    hash: sha256Hex(buffer)
  };
}
__name(readImageAsDataUrlWithMeta, "readImageAsDataUrlWithMeta");
async function readImagesAsDataUrlsByHash(ctx, urls, concurrency, timeout) {
  const refs = (urls || []).map((url, index) => ({ url: trimText(url), index })).filter((item) => item.url);
  const groupedByUrl = /* @__PURE__ */ new Map();
  for (const ref of refs) {
    if (!groupedByUrl.has(ref.url)) {
      groupedByUrl.set(ref.url, { url: ref.url, indexes: [] });
    }
    groupedByUrl.get(ref.url).indexes.push(ref.index);
  }
  const groups = Array.from(groupedByUrl.values());
  const downloaded = await mapWithConcurrency(
    groups,
    concurrency,
    async (group) => ({ ...group, meta: await readImageAsDataUrlWithMeta(ctx, group.url, timeout) })
  );
  const dataUrlByHash = /* @__PURE__ */ new Map();
  const result = new Array(urls.length);
  for (const item of downloaded) {
    const hash = trimText(item.meta.hash);
    const dataUrl = dataUrlByHash.get(hash) || item.meta.dataUrl;
    if (hash && !dataUrlByHash.has(hash)) {
      dataUrlByHash.set(hash, dataUrl);
    }
    for (const index of item.indexes) {
      result[index] = dataUrl;
    }
  }
  return result.filter(Boolean);
}
__name(readImagesAsDataUrlsByHash, "readImagesAsDataUrlsByHash");
async function describeImageWithModel({
  modelRef,
  imagePrompt,
  dataUrl
}) {
  if (!modelRef?.value) {
    return "未配置可用多模态模型，无法生成图片描述。";
  }
  const model = modelRef.value;
  if (!Array.isArray(model.modelInfo?.capabilities) || !model.modelInfo.capabilities.includes(import_types.ModelCapabilities.ImageInput)) {
    return "当前图片模型不支持图像输入。";
  }
  const content = [
    { type: "text", text: imagePrompt },
    { type: "image_url", image_url: { url: dataUrl } }
  ];
  let result;
  try {
    result = await model.invoke([new import_messages.HumanMessage({ content })]);
  } catch (error) {
    const reason = classifyImageError(error);
    logger.warn(
      "image model invoke failed, reason=%s, message=%s",
      reason,
      getErrorMessage(error)
    );
    throw error;
  }
  return (0, import_string.getMessageContent)(result.content);
}
__name(describeImageWithModel, "describeImageWithModel");
function toTextSegment(text) {
  return {
    type: "text",
    data: {
      text: String(text || "")
    }
  };
}
__name(toTextSegment, "toTextSegment");
function toImageSegment(dataUrl) {
  return {
    type: "image",
    data: {
      file: dataUrl
    }
  };
}
__name(toImageSegment, "toImageSegment");
function parseToolMessages(messages) {
  if (Array.isArray(messages)) return messages;
  if (typeof messages === "string") {
    const trimmed = messages.trim();
    if (!trimmed) return [];
    try {
      const parsed = JSON.parse(trimmed);
      if (Array.isArray(parsed)) return parsed;
      if (parsed && typeof parsed === "object") return [parsed];
    } catch {
      return [{ text: trimmed }];
    }
  }
  if (messages && typeof messages === "object") {
    return [messages];
  }
  return [];
}
__name(parseToolMessages, "parseToolMessages");
function normalizeImageUrls(item) {
  const urls = [];
  if (Array.isArray(item.images)) {
    urls.push(...item.images.filter((x) => typeof x === "string"));
  }
  return urls.map((u) => u.trim()).filter(Boolean);
}
__name(normalizeImageUrls, "normalizeImageUrls");
var MULTI_MSG_APP = "com.tencent.multimsg";
function parseArkJson(payload) {
  if (!payload.includes(MULTI_MSG_APP)) return void 0;
  try {
    const parsed = JSON.parse(payload);
    return parsed && typeof parsed === "object" ? parsed : void 0;
  } catch {
    return void 0;
  }
}
__name(parseArkJson, "parseArkJson");
function parseMultiMsgCard(element) {
  const attrs = element?.attrs;
  const raw = attrs?.data;
  let ark;
  if (typeof raw === "string") {
    ark = parseArkJson(raw);
  } else if (raw && typeof raw === "object") {
    if (raw.app === MULTI_MSG_APP) {
      ark = raw;
    } else if ("data" in raw) {
      const nested = raw.data;
      if (typeof nested === "string") {
        ark = parseArkJson(nested);
      } else if (nested && typeof nested === "object" && nested.app === MULTI_MSG_APP) {
        ark = nested;
      }
    }
  }
  if (ark?.app !== MULTI_MSG_APP) return void 0;
  const detail = ark.meta?.detail;
  const news = Array.isArray(detail?.news) ? detail.news : [];
  return {
    resid: trimText(detail?.resid),
    summary: trimText(detail?.summary) || trimText(ark.desc),
    news: news.map((item) => trimText(item?.text)).filter(Boolean)
  };
}
__name(parseMultiMsgCard, "parseMultiMsgCard");
function appendMessageText(message, text) {
  if (!text) return;
  if (typeof message.content === "string") {
    if (message.content && !message.content.endsWith("\n")) {
      message.content += "\n";
    }
    message.content += text;
    return;
  }
  const parts = Array.isArray(message.content) ? message.content : [];
  const lastPart = parts[parts.length - 1];
  const needsNewline = lastPart?.type === "text" && typeof lastPart.text === "string" && lastPart.text.length > 0 && !lastPart.text.endsWith("\n");
  message.content = [...parts, { type: "text", text: needsNewline ? `
${text}` : text }];
}
__name(appendMessageText, "appendMessageText");
function trimText(value) {
  if (typeof value === "string") return value.trim();
  if (typeof value === "number" || typeof value === "bigint" || typeof value === "boolean") {
    return String(value).trim();
  }
  return "";
}
__name(trimText, "trimText");
function escapeMarkdownAlt(text) {
  return trimText(text).replace(/\r?\n+/g, " ").replace(/\]/g, "\\]").slice(0, 300);
}
__name(escapeMarkdownAlt, "escapeMarkdownAlt");
function toMarkdownImage(description, source) {
  const url = trimText(source);
  if (!url) return "[图片]";
  if (isBase64DataUrl(url)) return renderBase64UrlTag(url, "图片");
  const alt = escapeMarkdownAlt(description) || "图片";
  return `![${alt}](${url})`;
}
__name(toMarkdownImage, "toMarkdownImage");
function toMarkdownMediaLink(kind, fileName, source) {
  const tag = kind === "video" ? "video" : "file";
  const defaultName = kind === "video" ? "视频" : "文件";
  const label = escapeMarkdownAlt(fileName) || defaultName;
  const url = trimText(source);
  if (isBase64DataUrl(url)) return renderBase64UrlTag(url, tag);
  if (!url || !isHttpOrHttpsUrl(url)) return `[${tag}:${label}]`;
  return `[${tag}:${label}](${url})`;
}
__name(toMarkdownMediaLink, "toMarkdownMediaLink");
async function mapWithConcurrency(items, concurrency, worker) {
  const list = Array.isArray(items) ? items : [];
  if (list.length === 0) return [];
  const limit = Math.max(1, Number.parseInt(String(concurrency || 1), 10) || 1);
  const size = Math.min(limit, list.length);
  const results = new Array(list.length);
  let cursor = 0;
  async function runner() {
    while (true) {
      const index = cursor;
      cursor += 1;
      if (index >= list.length) break;
      results[index] = await worker(list[index], index);
    }
  }
  __name(runner, "runner");
  await Promise.all(Array.from({ length: size }, () => runner()));
  return results;
}
__name(mapWithConcurrency, "mapWithConcurrency");
function pickTarget(session, input) {
  const groupId = trimText(input.groupId);
  const userId = trimText(input.userId);
  const targetType = trimText(input.targetType);
  if (groupId || targetType === "group") {
    const id = groupId || trimText(session.guildId) || trimText(session.channelId);
    if (!id) return { ok: false, error: "Missing groupId. Provide groupId or run inside a group session." };
    return { ok: true, type: "group", id };
  }
  if (userId || targetType === "private") {
    const id = userId || trimText(session.userId);
    if (!id) return { ok: false, error: "Missing userId for private target." };
    return { ok: true, type: "private", id };
  }
  const fallbackGroup = trimText(session.guildId) || trimText(session.channelId);
  if (fallbackGroup) {
    return { ok: true, type: "group", id: fallbackGroup };
  }
  return { ok: false, error: "Cannot determine target. Please provide groupId or userId." };
}
__name(pickTarget, "pickTarget");
async function sendForwardNodes({
  internal,
  target,
  nodes
}) {
  if (target.type === "group") {
    return await callApi(internal, "send_group_forward_msg", {
      group_id: target.id,
      message_seq: 0,
      messages: nodes
    });
  }
  return await callApi(internal, "send_private_forward_msg", {
    user_id: target.id,
    message_seq: 0,
    messages: nodes
  });
}
__name(sendForwardNodes, "sendForwardNodes");
async function fetchForwardMessages(internal, messageId) {
  const normalized = trimText(messageId);
  if (!normalized) return [];
  const extractMessagesArray = /* @__PURE__ */ __name((data) => {
    if (Array.isArray(data)) return data;
    if (!data || typeof data !== "object") return null;
    const envelope = data;
    const candidates = [
      envelope?.messages,
      envelope?.data?.messages,
      envelope?.data?.data?.messages,
      envelope?.result?.messages
    ];
    for (const item of candidates) {
      if (Array.isArray(item)) return item;
    }
    return null;
  }, "extractMessagesArray");
  const requestForwardByPayload = /* @__PURE__ */ __name(async (payload) => {
    try {
      const data = await callApi(internal, "get_forward_msg", payload);
      const messages = extractMessagesArray(data);
      if (Array.isArray(messages)) return messages;
      return [];
    } catch {
      return null;
    }
  }, "requestForwardByPayload");
  const primaryAttempts = [
    { message_id: normalized },
    { id: normalized }
  ];
  for (const payload of primaryAttempts) {
    const messages = await requestForwardByPayload(payload);
    if (Array.isArray(messages) && messages.length > 0) return messages;
  }
  const getMessageById = /* @__PURE__ */ __name(async (id) => {
    try {
      if (typeof internal.getMsg === "function") {
        return await internal.getMsg(id);
      }
      return await callApi(internal, "get_msg", { message_id: id });
    } catch {
      return null;
    }
  }, "getMessageById");
  const collectForwardIdsFromSegments = /* @__PURE__ */ __name((segments) => {
    const result = [];
    if (!Array.isArray(segments)) return result;
    for (const segment of segments) {
      const type = trimText(segment?.type);
      if (type !== "forward") continue;
      const data = segment?.data || {};
      const id = trimText(data.id) || trimText(data.message_id);
      if (id) result.push(id);
    }
    return result;
  }, "collectForwardIdsFromSegments");
  const msgData = await getMessageById(normalized);
  const nestedIds = [
    ...collectForwardIdsFromSegments(msgData?.message),
    ...collectForwardIdsFromSegments(msgData?.data?.message)
  ];
  const uniqueNestedIds = Array.from(new Set(nestedIds));
  for (const forwardId of uniqueNestedIds) {
    const messagesById = await requestForwardByPayload({ id: forwardId });
    if (Array.isArray(messagesById) && messagesById.length > 0) return messagesById;
    const messagesByMsgId = await requestForwardByPayload({ message_id: forwardId });
    if (Array.isArray(messagesByMsgId) && messagesByMsgId.length > 0) return messagesByMsgId;
  }
  const fallback = await requestForwardByPayload({ message_id: normalized });
  return Array.isArray(fallback) ? fallback : [];
}
__name(fetchForwardMessages, "fetchForwardMessages");
function extractReplyIdFromRawMessage(rawMessage) {
  const raw = trimText(rawMessage);
  if (!raw) return "";
  const matched = /\[CQ:reply,[^\]]*?\bid=([^,\]]+)/i.exec(raw);
  return trimText(matched?.[1]);
}
__name(extractReplyIdFromRawMessage, "extractReplyIdFromRawMessage");
async function fetchBotQQNickname(internal) {
  try {
    if (typeof internal.getLoginInfo === "function") {
      const data2 = await internal.getLoginInfo();
      return trimText(data2?.nickname);
    }
    const data = await callApi(internal, "get_login_info", {});
    return trimText(data?.nickname);
  } catch {
    return "";
  }
}
__name(fetchBotQQNickname, "fetchBotQQNickname");
async function fetchGroupMember(internal, groupId, userId) {
  try {
    if (!groupId || !userId) return null;
    if (typeof internal.getGroupMemberInfo === "function") {
      return await internal.getGroupMemberInfo(groupId, userId, false);
    }
    return await callApi(internal, "get_group_member_info", {
      group_id: groupId,
      user_id: userId,
      no_cache: false
    });
  } catch {
    return null;
  }
}
__name(fetchGroupMember, "fetchGroupMember");
function collectNicknameCandidates(member, userId, fallbackNames = []) {
  const candidates = [
    member?.card,
    member?.remark,
    member?.displayName,
    member?.nick,
    member?.nickname,
    member?.name,
    member?.user?.nickname,
    member?.user?.name,
    ...fallbackNames,
    userId
  ];
  return candidates.map((name2) => trimText(name2)).filter(Boolean);
}
__name(collectNicknameCandidates, "collectNicknameCandidates");
async function resolveUserDisplayName({
  internal,
  target,
  userId,
  fallbackNames = [],
  nameCache
}) {
  const normalizedUserId = trimText(userId);
  if (!normalizedUserId) return "";
  if (nameCache && nameCache.has(normalizedUserId)) {
    return nameCache.get(normalizedUserId);
  }
  let member = null;
  if (target?.type === "group") {
    member = await fetchGroupMember(internal, target.id, normalizedUserId);
  }
  const name2 = collectNicknameCandidates(member, normalizedUserId, fallbackNames)[0] || normalizedUserId;
  if (nameCache) {
    nameCache.set(normalizedUserId, name2);
  }
  return name2;
}
__name(resolveUserDisplayName, "resolveUserDisplayName");
async function resolveBotDisplayName({ internal, session, target, config, botId, nameCache }) {
  const sendToolConfig = getSendToolConfig(config);
  const qqNickname = await fetchBotQQNickname(internal);
  const fallbackNames = [
    qqNickname,
    sendToolConfig.botDisplayName,
    trimText(session.bot?.user?.name)
  ].filter(Boolean);
  if (target?.type === "group") {
    return await resolveUserDisplayName({
      internal,
      target,
      userId: botId,
      fallbackNames,
      nameCache
    });
  }
  return fallbackNames[0] || botId;
}
__name(resolveBotDisplayName, "resolveBotDisplayName");
function extractSegmentsFromContent(content) {
  if (Array.isArray(content)) return content;
  if (typeof content === "string") return [toTextSegment(content)];
  return [];
}
__name(extractSegmentsFromContent, "extractSegmentsFromContent");
function dedupeOrdered(list) {
  const seen = /* @__PURE__ */ new Set();
  const result = [];
  for (const item of list || []) {
    const value = trimText(item);
    if (!value || seen.has(value)) continue;
    seen.add(value);
    result.push(value);
  }
  return result;
}
__name(dedupeOrdered, "dedupeOrdered");
function formatMessageTime(value) {
  if (value === null || value === void 0 || value === "") return "";
  let ms = NaN;
  if (typeof value === "number") {
    ms = value < 1e12 ? value * 1e3 : value;
  } else if (typeof value === "string") {
    const trimmed = value.trim();
    if (!trimmed) return "";
    const numeric = Number(trimmed);
    if (Number.isFinite(numeric)) {
      ms = numeric < 1e12 ? numeric * 1e3 : numeric;
    } else {
      const parsed = Date.parse(trimmed);
      ms = Number.isFinite(parsed) ? parsed : NaN;
    }
  } else {
    return "";
  }
  if (!Number.isFinite(ms)) return "";
  const date = new Date(ms);
  if (Number.isNaN(date.getTime())) return "";
  const parts = new Intl.DateTimeFormat("zh-CN", {
    timeZone: "Asia/Shanghai",
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false
  }).formatToParts(date);
  const map = {};
  for (const part of parts) {
    map[part.type] = part.value;
  }
  return `${map.year || "0000"}-${map.month || "00"}-${map.day || "00"} ${map.hour || "00"}:${map.minute || "00"}:${map.second || "00"}`;
}
__name(formatMessageTime, "formatMessageTime");
function extractMessageId(message) {
  return trimText(message?.message_id) || trimText(message?.id) || trimText(message?.real_id) || trimText(message?.message_seq) || "";
}
__name(extractMessageId, "extractMessageId");
function collectMessageIndexKeys(message) {
  const keys = dedupeOrdered([
    trimText(message?.message_id),
    trimText(message?.id),
    trimText(message?.real_id),
    trimText(message?.message_seq),
    trimText(message?.real_seq)
  ]).filter(Boolean);
  return keys;
}
__name(collectMessageIndexKeys, "collectMessageIndexKeys");
function normalizeReadBudget(budget) {
  if (budget && typeof budget === "object") return budget;
  return {
    startedAt: Date.now(),
    maxMs: READ_PARSE_MAX_MS,
    truncated: false,
    timedOut: false
  };
}
__name(normalizeReadBudget, "normalizeReadBudget");
function shouldStopReadParse(budget) {
  if (!budget) return false;
  const now = Date.now();
  if (now - budget.startedAt > budget.maxMs) {
    budget.truncated = true;
    budget.timedOut = true;
    return true;
  }
  return false;
}
__name(shouldStopReadParse, "shouldStopReadParse");
function getReadBudgetRemainingMs(budget) {
  if (!budget) return Number.POSITIVE_INFINITY;
  return Math.max(0, budget.maxMs - (Date.now() - budget.startedAt));
}
__name(getReadBudgetRemainingMs, "getReadBudgetRemainingMs");
function getMessageSegments(message) {
  const fromContent = extractSegmentsFromContent(message?.content);
  if (fromContent.length > 0) return fromContent;
  const fromDataContent = extractSegmentsFromContent(message?.data?.content);
  if (fromDataContent.length > 0) return fromDataContent;
  const fromMessage = extractSegmentsFromContent(message?.message);
  if (fromMessage.length > 0) return fromMessage;
  const fromDataMessage = extractSegmentsFromContent(message?.data?.message);
  if (fromDataMessage.length > 0) return fromDataMessage;
  const raw = trimText(message?.raw_message);
  if (raw) return [toTextSegment(raw)];
  return [];
}
__name(getMessageSegments, "getMessageSegments");
function isStickerImage(type, data) {
  return type === "mface" || data.sticker === true || data.subType === 1 || data["sub-type"] === 1 || data.sub_type === 1 || data.summary === "[动画表情]";
}
__name(isStickerImage, "isStickerImage");
function collectImageTasks({ entry, sources, imageConfig, imageTasks }) {
  let skipped = 0;
  for (const item of sources) {
    if (imageConfig.skipSticker && item.sticker) {
      entry.contentParts.push("[表情包]");
      skipped += 1;
      continue;
    }
    imageTasks.push({
      entry,
      source: item.source,
      sourceHash: item.sourceHash,
      messageId: entry.messageId || "-"
    });
  }
  if (skipped > 0) {
    logger.info(
      "image parse skipped stickers, messageId=%s, stickerCount=%d",
      entry.messageId || "-",
      skipped
    );
  }
}
__name(collectImageTasks, "collectImageTasks");
function appendImageResult(image) {
  for (const ref of image.refs || []) {
    ref.entry.contentParts.push(toMarkdownImage(image.description, ref.source));
  }
}
__name(appendImageResult, "appendImageResult");
async function describeImageTasks(args) {
  if (!args.imageTasks.length) return;
  const totalStart = Date.now();
  const bySource = /* @__PURE__ */ new Map();
  for (const task of args.imageTasks) {
    const source = trimText(task.source);
    const hash = trimText(task.sourceHash);
    const key = hash ? `hash:${hash}` : `url:${source}`;
    if (!key) continue;
    if (!bySource.has(key)) {
      bySource.set(key, { source: task.source, sourceHash: hash, refs: [] });
    }
    bySource.get(key).refs.push(task);
  }
  const sourceTasks = Array.from(bySource.values());
  const sourceDedup = Math.max(0, args.imageTasks.length - sourceTasks.length);
  logger.info(
    "image parse global batch start, imageCount=%d, sourceGroupCount=%d, sourceDedupSaved=%d, concurrency=%d, timeoutSeconds=%d",
    args.imageTasks.length,
    sourceTasks.length,
    sourceDedup,
    args.imageConfig.taskConcurrency,
    args.imageConfig.requestTimeoutSeconds
  );
  const downloaded = await mapWithConcurrency(
    sourceTasks,
    args.imageConfig.taskConcurrency,
    async (task) => {
      const startedAt = Date.now();
      if (shouldStopReadParse(args.budget) || getReadBudgetRemainingMs(args.budget) <= 500) {
        return { ...task, description: "", reason: "budget_low", costMs: Date.now() - startedAt };
      }
      let lastError;
      for (const source of dedupeOrdered([task.source, ...task.refs.map((ref) => ref.source)])) {
        try {
          const meta = await readImageAsDataUrlWithMeta(
            args.ctx,
            source,
            args.imageConfig.requestTimeoutMs
          );
          return { ...task, source, meta, costMs: Date.now() - startedAt };
        } catch (error) {
          lastError = error;
        }
      }
      const reason = classifyImageError(lastError);
      return {
        ...task,
        description: `图片解析失败(${reason})：${getErrorMessage(lastError)}`,
        reason,
        costMs: Date.now() - startedAt
      };
    }
  );
  const failed = downloaded.filter((item) => !item.meta);
  failed.forEach(appendImageResult);
  const byHash = /* @__PURE__ */ new Map();
  for (const item of downloaded) {
    if (!item.meta) continue;
    if (!byHash.has(item.meta.hash)) {
      byHash.set(item.meta.hash, {
        source: item.source,
        hash: item.meta.hash,
        mime: item.meta.mime,
        dataUrl: item.meta.dataUrl,
        refs: []
      });
    }
    byHash.get(item.meta.hash).refs.push(...item.refs);
  }
  const hashTasks = Array.from(byHash.values());
  const hashDedup = Math.max(0, downloaded.filter((item) => item.meta).length - hashTasks.length);
  const modelName = resolveModelName(args.ctx, args.config) || "none";
  const described = await mapWithConcurrency(
    hashTasks,
    args.imageConfig.taskConcurrency,
    async (task) => {
      const startedAt = Date.now();
      const cacheKey = buildImageDescriptionCacheKey({
        imageHash: task.hash,
        imagePrompt: args.imageConfig.prompt,
        modelName
      });
      if (shouldStopReadParse(args.budget) || getReadBudgetRemainingMs(args.budget) <= 500) {
        return { ...task, description: "", reason: "budget_low", costMs: Date.now() - startedAt, cacheHit: false };
      }
      const cached = await args.cacheService.get(cacheKey);
      if (cached && typeof cached === "object" && trimText(cached.imageHash) === task.hash) {
        return {
          ...task,
          description: trimText(cached.description),
          reason: trimText(cached.reason),
          costMs: Date.now() - startedAt,
          cacheHit: true
        };
      }
      let description = "";
      let reason = "";
      if (task.mime === "image/gif") {
        reason = "gif_skipped";
      } else {
        try {
          description = await describeImageWithModel({
            modelRef: await args.ensureImageModelRef(),
            imagePrompt: args.imageConfig.prompt,
            dataUrl: task.dataUrl
          });
        } catch (error) {
          reason = classifyImageError(error);
          description = `图片解析失败(${reason})：${getErrorMessage(error)}`;
        }
      }
      await args.cacheService.set(cacheKey, {
        imageHash: task.hash,
        mime: task.mime,
        modelName,
        promptHash: sha256Hex(args.imageConfig.prompt),
        description: trimText(description),
        reason: trimText(reason)
      });
      return {
        ...task,
        description,
        reason,
        costMs: Date.now() - startedAt,
        cacheHit: false
      };
    }
  );
  described.forEach(appendImageResult);
  const all = [...failed, ...described];
  const reasonCount = {};
  for (const item of all) {
    const reason = trimText(item.reason);
    if (reason) reasonCount[reason] = (reasonCount[reason] || 0) + 1;
  }
  logger.info(
    "image parse global batch done, imageCount=%d, sourceGroupCount=%d, uniqueHashCount=%d, sourceDedupSaved=%d, hashDedupSaved=%d, cacheHit=%d, described=%d, placeholder=%d, costMs=%d, reasons=%s",
    args.imageTasks.length,
    sourceTasks.length,
    hashTasks.length,
    sourceDedup,
    hashDedup,
    described.filter((item) => item.cacheHit).length,
    described.filter((item) => trimText(item.description) && !trimText(item.reason)).length,
    all.filter((item) => !trimText(item.description)).length,
    Date.now() - totalStart,
    JSON.stringify(reasonCount)
  );
}
__name(describeImageTasks, "describeImageTasks");
async function parseForwardMessages({
  ctx,
  internal,
  ensureImageModelRef,
  cacheService,
  config,
  messages,
  depth,
  visited,
  budget
}) {
  const result = [];
  const stagedEntries = [];
  const imageTasks = [];
  const readToolConfig = getReadToolConfig(config);
  const imageConfig = getImageServiceConfig(config);
  const parseBudget = normalizeReadBudget(budget);
  for (const message of messages || []) {
    if (shouldStopReadParse(parseBudget)) break;
    const sender = message?.sender || {};
    const senderId = trimText(sender.user_id) || trimText(sender.uin) || trimText(message?.user_id) || "";
    const senderName = trimText(sender.nickname) || trimText(message?.nickname) || senderId || "unknown";
    const messageId = extractMessageId(message);
    const entry = {
      messageId,
      indexKeys: collectMessageIndexKeys(message),
      nickname: senderName,
      userId: senderId,
      time: formatMessageTime(message?.time),
      quote: "",
      contentParts: [],
      forwards: []
    };
    const segments = getMessageSegments(message);
    const imageSources = [];
    for (const segment of segments) {
      const type = segment?.type;
      const data = segment?.data || {};
      if (type === "text") {
        const text = trimText(data.text);
        if (text) entry.contentParts.push(text);
        continue;
      }
      if (type === "reply") {
        const quoteId = trimText(data.id) || trimText(data.message_id) || trimText(data.real_id) || trimText(data.message_seq) || trimText(data.real_seq) || trimText(data.seq);
        if (quoteId && !entry.quote) entry.quote = quoteId;
        continue;
      }
      if (type === "image" || type === "mface") {
        const source = trimText(data.url);
        if (source) {
          imageSources.push({
            source,
            sourceHash: extractImageIdentityHash(data),
            sticker: isStickerImage(type, data)
          });
        }
        continue;
      }
      if (type === "video") {
        const source = trimText(data.url);
        const fileName = trimText(data.file) || trimText(data.name);
        entry.contentParts.push(toMarkdownMediaLink("video", fileName, source));
        continue;
      }
      if (type === "file") {
        const source = trimText(data.url) || trimText(data.file_id);
        const fileName = trimText(data.file) || trimText(data.name);
        entry.contentParts.push(toMarkdownMediaLink("file", fileName, source));
        continue;
      }
      if (type === "node") {
        if (shouldStopReadParse(parseBudget)) break;
        const nested = await parseForwardMessages({
          ctx,
          internal,
          ensureImageModelRef,
          cacheService,
          config,
          messages: [{
            sender: {
              user_id: data.user_id,
              nickname: data.nickname
            },
            time: message?.time,
            content: data.content
          }],
          depth,
          visited,
          budget: parseBudget
        });
        if (nested.length) {
          entry.forwards.push(...nested);
        }
        continue;
      }
      if (type === "forward") {
        if (depth <= 0) {
          entry.contentParts.push("[聊天记录]");
          continue;
        }
        if (shouldStopReadParse(parseBudget)) break;
        const nestedId = trimText(data.id) || trimText(data.message_id);
        const inlineContent = Array.isArray(data.content) ? data.content : [];
        if (inlineContent.length > 0) {
          const nested = await parseForwardMessages({
            ctx,
            internal,
            ensureImageModelRef,
            cacheService,
            config,
            messages: inlineContent,
            depth: depth - 1,
            visited,
            budget: parseBudget
          });
          if (nested.length) {
            entry.forwards.push(...nested);
          }
          continue;
        }
        if (!nestedId || visited.has(nestedId)) continue;
        visited.add(nestedId);
        try {
          if (shouldStopReadParse(parseBudget)) break;
          const nestedMessages = await fetchForwardMessages(internal, nestedId);
          const nested = await parseForwardMessages({
            ctx,
            internal,
            ensureImageModelRef,
            cacheService,
            config,
            messages: nestedMessages,
            depth: depth - 1,
            visited,
            budget: parseBudget
          });
          if (nested.length) {
            entry.forwards.push(...nested);
          }
        } catch (error) {
          entry.contentParts.push(`嵌套转发读取失败(${nestedId})：${getErrorMessage(error)}`);
        }
      }
    }
    if (!entry.quote) {
      const quoteIdFromRaw = extractReplyIdFromRawMessage(message?.raw_message);
      if (quoteIdFromRaw) entry.quote = quoteIdFromRaw;
    }
    if (imageSources.length) {
      const canDescribeImages = readToolConfig.describeImageInRead && !shouldStopReadParse(parseBudget) && getReadBudgetRemainingMs(parseBudget) > 3e3;
      if (!canDescribeImages) {
        for (const { source } of imageSources) {
          entry.contentParts.push(toMarkdownImage("", source));
        }
        logger.info(
          "image parse batch skipped describe, messageId=%s, imageCount=%d, reason=%s",
          entry.messageId || "-",
          imageSources.length,
          readToolConfig.describeImageInRead ? "budget_low" : "disabled"
        );
      } else {
        collectImageTasks({ entry, sources: imageSources, imageConfig, imageTasks });
      }
    }
    stagedEntries.push(entry);
    if (shouldStopReadParse(parseBudget)) break;
  }
  await describeImageTasks({
    ctx,
    ensureImageModelRef,
    cacheService,
    config,
    imageConfig,
    imageTasks,
    budget: parseBudget
  });
  for (const entry of stagedEntries) {
    const dedupedContentParts = dedupeOrdered(entry.contentParts);
    const content = dedupedContentParts.join("").slice(0, READ_CONTENT_MAX_CHARS);
    if (content || entry.forwards.length > 0) {
      result.push({
        messageId: entry.messageId,
        indexKeys: Array.isArray(entry.indexKeys) ? entry.indexKeys : [],
        nickname: entry.nickname,
        userId: entry.userId,
        time: entry.time,
        quote: entry.quote,
        content,
        forward: entry.forwards
      });
    }
  }
  const seen = /* @__PURE__ */ new Set();
  const compact = [];
  for (const item of result) {
    const forwardIds = Array.isArray(item.forward) ? item.forward.map((child) => trimText(child?.messageId)).join(",") : "";
    const key = `${item.messageId}|${item.userId}|${item.nickname}|${item.time}|${item.quote}|${item.content}|${forwardIds}`;
    if (seen.has(key)) continue;
    seen.add(key);
    compact.push(item);
  }
  return compact;
}
__name(parseForwardMessages, "parseForwardMessages");
var ReadForwardMsgTool = class extends import_tools.StructuredTool {
  static {
    __name(this, "ReadForwardMsgTool");
  }
  deps;
  name;
  description;
  schema;
  constructor(deps) {
    super({});
    this.deps = deps;
    const cfg = getReadToolConfig(deps.config);
    this.name = cfg.name;
    this.description = cfg.description;
    this.schema = import_zod.z.object({
      messageId: import_zod.z.string().min(1).describe("目标合并转发消息 ID。"),
      maxDepth: import_zod.z.number().int().min(1).max(8).optional().describe("嵌套合并转发解析层数（含读取的记录本身），默认使用插件配置值。")
    });
  }
  async _call(input, _manager, runnable) {
    try {
      const checked = ensureOnebotSession(runnable, this.deps.config);
      if (isEnsureSessionFailure(checked)) return checked.error;
      const { internal } = checked;
      const messageId = trimText(input.messageId);
      const readToolConfig = getReadToolConfig(this.deps.config);
      const imageConfig = getImageServiceConfig(this.deps.config);
      const maxDepth = Number.isInteger(input.maxDepth) ? input.maxDepth : readToolConfig.maxParseDepth;
      const nestedDepth = Math.max(0, maxDepth - 1);
      const cacheKey = buildReadCacheKey({
        messageId,
        maxDepth,
        describeImageInRead: readToolConfig.describeImageInRead,
        skipSticker: imageConfig.skipSticker
      });
      const cached = await this.deps.cacheService.get(cacheKey);
      if (Array.isArray(cached)) {
        logger.info(
          "read_forward_msg cache hit, count: %d, messageId: %s, maxDepth: %d",
          cached.length,
          messageId,
          maxDepth
        );
        return JSON.stringify(cached, null, 2);
      }
      const rootMessages = await fetchForwardMessages(internal, messageId);
      const budget = {
        startedAt: Date.now(),
        maxMs: READ_PARSE_MAX_MS,
        truncated: false,
        timedOut: false
      };
      logger.info("read_forward_msg get_forward_msg count: %d, messageId: %s", rootMessages.length, messageId);
      const parsed = await parseForwardMessages({
        ctx: this.deps.ctx,
        internal,
        ensureImageModelRef: this.deps.ensureImageModelRef,
        cacheService: this.deps.cacheService,
        config: this.deps.config,
        messages: rootMessages,
        depth: nestedDepth,
        visited: /* @__PURE__ */ new Set([messageId]),
        budget
      });
      if (budget.timedOut) {
        throw new Error(`read forward message parse timeout after ${READ_PARSE_MAX_MS}ms`);
      }
      logger.info(
        "read_forward_msg parsed count: %d, truncated: %s, costMs: %d, messageId: %s",
        parsed.length,
        budget.truncated ? "true" : "false",
        Date.now() - budget.startedAt,
        messageId
      );
      const normalizeOutputEntry = /* @__PURE__ */ __name((item) => {
        const output = {
          nickname: trimText(item?.nickname),
          user_id: trimText(item?.userId),
          time: trimText(item?.time),
          content: trimText(item?.content)
        };
        const quoteId = trimText(item?.quote);
        if (quoteId) {
          output.hasQuote = true;
        }
        if (Array.isArray(item?.forward) && item.forward.length > 0) {
          output.forward = item.forward.map((child) => normalizeOutputEntry(child));
        }
        return output;
      }, "normalizeOutputEntry");
      const messages = parsed.map((item) => normalizeOutputEntry(item));
      await this.deps.cacheService.set(cacheKey, messages);
      logger.info(
        "read_forward_msg cache set, count: %d, messageId: %s, maxDepth: %d",
        messages.length,
        messageId,
        maxDepth
      );
      return JSON.stringify(messages, null, 2);
    } catch (error) {
      logger.warn("read_forward_msg failed: %s", formatErrorForLog(error));
      return `read_forward_msg failed: ${getErrorMessage(error)}`;
    }
  }
};
var SendForwardMsgTool = class extends import_tools.StructuredTool {
  static {
    __name(this, "SendForwardMsgTool");
  }
  deps;
  name;
  description;
  schema;
  constructor(deps) {
    super({});
    this.deps = deps;
    const cfg = getSendToolConfig(deps.config);
    this.name = cfg.name;
    this.description = cfg.description;
    this.schema = import_zod.z.object({
      messages: import_zod.z.union([
        import_zod.z.string(),
        import_zod.z.array(
          import_zod.z.object({
            text: import_zod.z.string().optional(),
            images: import_zod.z.array(import_zod.z.string()).optional()
          })
        )
      ]).describe("消息数组，支持 JSON 字符串。每条可包含 text 与 images。"),
      targetType: import_zod.z.enum(["group", "private"]).optional().describe("发送目标类型，不填则自动判断（群聊默认 group，私聊默认 private）。"),
      groupId: import_zod.z.string().optional().describe("目标群号，不填则使用当前群号。"),
      userId: import_zod.z.string().optional().describe("目标用户 QQ 号，用于私聊发送；不填则使用当前会话用户。在群聊中设置 targetType 为 private 时必填。")
    });
  }
  async _call(input, _manager, runnable) {
    try {
      const checked = ensureOnebotSession(runnable, this.deps.config);
      if (isEnsureSessionFailure(checked)) return checked.error;
      const { session, internal } = checked;
      const targetInfo = pickTarget(session, input);
      if (isTargetFailure(targetInfo)) return targetInfo.error;
      const target = targetInfo;
      const botId = trimText(session.bot?.selfId) || trimText(session.selfId) || "bot";
      const imageConfig = getImageServiceConfig(this.deps.config);
      const nameCache = /* @__PURE__ */ new Map();
      const displayName = await resolveBotDisplayName({
        internal,
        session,
        target,
        config: this.deps.config,
        botId,
        nameCache
      });
      const items = parseToolMessages(input.messages);
      if (!items.length) return "messages is empty.";
      const nodes = [];
      for (const item of items) {
        const text = trimText(item?.text);
        const imageUrls = normalizeImageUrls(item || {});
        const content = [];
        if (text) {
          content.push(toTextSegment(text));
        }
        const dataUrls = await readImagesAsDataUrlsByHash(
          this.deps.ctx,
          imageUrls,
          imageConfig.taskConcurrency,
          imageConfig.requestTimeoutMs
        );
        for (const dataUrl of dataUrls) {
          content.push(toImageSegment(dataUrl));
        }
        if (!content.length) continue;
        nodes.push({
          type: "node",
          data: {
            user_id: botId,
            nickname: displayName,
            message_seq: 0,
            content
          }
        });
      }
      if (!nodes.length) {
        return "No valid message node generated. Provide text or images.";
      }
      const data = await sendForwardNodes({ internal, target, nodes });
      const messageId = data?.message_id || data?.res_id || "";
      return `发送成功，节点数：${nodes.length}，目标：${target.type}:${target.id}${messageId ? `，message_id:${messageId}` : ""}`;
    } catch (error) {
      logger.warn("send_forward_msg failed: %s", formatErrorForLog(error));
      return `send_forward_msg failed: ${getErrorMessage(error)}`;
    }
  }
};
var SendFakeMsgTool = class extends import_tools.StructuredTool {
  static {
    __name(this, "SendFakeMsgTool");
  }
  deps;
  name;
  description;
  schema;
  constructor(deps) {
    super({});
    this.deps = deps;
    const cfg = getFakeToolConfig(deps.config);
    this.name = cfg.name;
    this.description = cfg.description;
    this.schema = import_zod.z.object({
      messages: import_zod.z.union([
        import_zod.z.string(),
        import_zod.z.array(
          import_zod.z.object({
            senderId: import_zod.z.string().optional(),
            senderName: import_zod.z.string().optional(),
            text: import_zod.z.string().optional(),
            images: import_zod.z.array(import_zod.z.string()).optional()
          })
        )
      ]).describe("伪造消息数组，支持 JSON 字符串。"),
      targetType: import_zod.z.enum(["group", "private"]).optional().describe("发送目标类型，不填则自动判断（群聊默认 group，私聊默认 private）。"),
      groupId: import_zod.z.string().optional().describe("目标群号，不填则使用当前群号。"),
      userId: import_zod.z.string().optional().describe("目标用户 QQ 号，用于私聊发送；不填则使用当前会话用户。在群聊中设置 targetType 为 private 时必填。")
    });
  }
  async _call(input, _manager, runnable) {
    try {
      const checked = ensureOnebotSession(runnable, this.deps.config);
      if (isEnsureSessionFailure(checked)) return checked.error;
      const { session, internal } = checked;
      const targetInfo = pickTarget(session, input);
      if (isTargetFailure(targetInfo)) return targetInfo.error;
      const target = targetInfo;
      const items = parseToolMessages(input.messages);
      if (!items.length) return "messages is empty.";
      const imageConfig = getImageServiceConfig(this.deps.config);
      const nameCache = /* @__PURE__ */ new Map();
      const nodes = [];
      for (const item of items) {
        const senderId = trimText(item?.senderId);
        if (!senderId) continue;
        const senderName = await resolveUserDisplayName({
          internal,
          target,
          userId: senderId,
          fallbackNames: [trimText(item?.senderName)].filter(Boolean),
          nameCache
        });
        const text = trimText(item?.text);
        const imageUrls = normalizeImageUrls(item || {});
        const content = [];
        if (text) {
          content.push(toTextSegment(text));
        }
        const dataUrls = await readImagesAsDataUrlsByHash(
          this.deps.ctx,
          imageUrls,
          imageConfig.taskConcurrency,
          imageConfig.requestTimeoutMs
        );
        for (const dataUrl of dataUrls) {
          content.push(toImageSegment(dataUrl));
        }
        if (!content.length) continue;
        nodes.push({
          type: "node",
          data: {
            user_id: senderId,
            nickname: senderName,
            message_seq: 0,
            content
          }
        });
      }
      if (!nodes.length) {
        return "No valid fake message generated. Every message needs senderId and text/images.";
      }
      const data = await sendForwardNodes({ internal, target, nodes });
      const messageId = data?.message_id || data?.res_id || "";
      return `发送成功，伪造节点数：${nodes.length}，目标：${target.type}:${target.id}${messageId ? `，message_id:${messageId}` : ""}`;
    } catch (error) {
      logger.warn("send_fake_msg failed: %s", formatErrorForLog(error));
      return `send_fake_msg failed: ${getErrorMessage(error)}`;
    }
  }
};
var DescribeImageByUrlTool = class extends import_tools.StructuredTool {
  static {
    __name(this, "DescribeImageByUrlTool");
  }
  deps;
  name;
  description;
  schema;
  constructor(deps) {
    super({});
    this.deps = deps;
    const cfg = getDescribeImageToolConfig(deps.config);
    this.name = cfg.name;
    this.description = cfg.description;
    this.schema = import_zod.z.object({
      url: import_zod.z.string().optional().describe("图片 URL。"),
      requirement: import_zod.z.string().optional().describe("补充描述要求，会追加到提示词末尾。")
    });
  }
  async _call(input) {
    try {
      const sourceUrl = trimText(input?.url);
      if (!sourceUrl) {
        return "Missing image url. Please provide url.";
      }
      const requirement = trimText(input?.requirement);
      const imageConfig = getImageServiceConfig(this.deps.config);
      const finalPrompt = requirement ? `${imageConfig.prompt}

补充描述要求：${requirement}` : imageConfig.prompt;
      const imageMeta = await readImageAsDataUrlWithMeta(
        this.deps.ctx,
        sourceUrl,
        imageConfig.requestTimeoutMs
      );
      if (imageMeta.mime === "image/gif") {
        return JSON.stringify({
          url: sourceUrl,
          hash: imageMeta.hash,
          skipped: true,
          reason: "gif_skipped",
          description: ""
        }, null, 2);
      }
      const modelName = resolveModelName(this.deps.ctx, this.deps.config) || "none";
      const cacheKey = buildImageDescriptionCacheKey({
        imageHash: imageMeta.hash,
        imagePrompt: finalPrompt,
        modelName
      });
      const cached = await this.deps.cacheService.get(cacheKey);
      if (cached && typeof cached === "object" && trimText(cached.imageHash) === imageMeta.hash) {
        return JSON.stringify({
          url: sourceUrl,
          hash: imageMeta.hash,
          requirement: requirement || "",
          description: trimText(cached.description),
          cached: true
        }, null, 2);
      }
      const modelRef = await this.deps.ensureImageModelRef();
      const description = await describeImageWithModel({
        modelRef,
        imagePrompt: finalPrompt,
        dataUrl: imageMeta.dataUrl
      });
      await this.deps.cacheService.set(cacheKey, {
        imageHash: imageMeta.hash,
        mime: imageMeta.mime,
        modelName,
        promptHash: sha256Hex(finalPrompt),
        description: trimText(description),
        reason: ""
      });
      return JSON.stringify({
        url: sourceUrl,
        hash: imageMeta.hash,
        requirement: requirement || "",
        description: trimText(description)
      }, null, 2);
    } catch (error) {
      logger.warn("describe_image_by_url failed: %s", formatErrorForLog(error));
      return `describe_image_by_url failed: ${getErrorMessage(error)}`;
    }
  }
};
var Config = import_koishi.Schema.intersect([
  import_koishi.Schema.object({
    protocolService: import_koishi.Schema.object({
      protocol: import_koishi.Schema.union([
        import_koishi.Schema.const("napcat").description("NapCat"),
        import_koishi.Schema.const("llbot").description("LLBot")
      ]).default(DEFAULT_PROTOCOL).description("OneBot 协议")
    }).description("协议选择"),
    readTool: import_koishi.Schema.object({
      enable: import_koishi.Schema.boolean().default(true).description("是否启用（读取并解析合并转发消息，只提取文本和图片；图片可调用多模态模型生成描述）"),
      name: import_koishi.Schema.string().default("read_forward_msg").description("读取合并转发工具名（提供给 ChatLuna 调用）"),
      description: import_koishi.Schema.string().default("读取 OneBot 合并转发消息内容。支持递归解析嵌套合并转发，提取文本、图片、视频与文件，并可调用多模态模型生成图片描述。").description("读取合并转发工具描述"),
      maxParseDepth: import_koishi.Schema.number().min(1).max(8).default(3).description("嵌套合并转发解析层数（含读取的记录本身）"),
      describeImageInRead: import_koishi.Schema.boolean().default(true).description("读取合并转发时是否为图片生成描述")
    }).description("读取工具"),
    sendTool: import_koishi.Schema.object({
      enable: import_koishi.Schema.boolean().default(true).description("是否启用（以 Bot 自身身份发送合并转发，支持文本与图片 URL，自动转 Base64 上传）"),
      name: import_koishi.Schema.string().default("send_forward_msg").description("Bot 身份发送合并转发工具名（提供给 ChatLuna 调用）"),
      description: import_koishi.Schema.string().default("以 Bot 自身身份发送合并转发消息，支持文本和图片 URL。").description("Bot 身份发送合并转发工具描述"),
      botDisplayName: import_koishi.Schema.string().default("").description("发送时显示昵称，留空则自动推断")
    }).description("发送工具"),
    fakeTool: import_koishi.Schema.object({
      enable: import_koishi.Schema.boolean().default(true).description("是否启用（以任意用户 ID/昵称伪造节点发送合并转发，支持文本与图片 URL，自动转 Base64 上传）"),
      name: import_koishi.Schema.string().default("send_fake_msg").description("伪造身份发送合并转发工具名（提供给 ChatLuna 调用）"),
      description: import_koishi.Schema.string().default("以任意 senderId/senderName 伪造消息节点发送合并转发，支持文本和图片 URL。").description("伪造身份发送合并转发工具描述")
    }).description("伪造工具"),
    describeImageTool: import_koishi.Schema.object({
      enable: import_koishi.Schema.boolean().default(true).description("是否启用（按 URL 获取图像描述，可附加补充描述要求）"),
      name: import_koishi.Schema.string().default("describe_image_by_url").description("按 URL 获取图像描述工具名（提供给 ChatLuna 调用）"),
      description: import_koishi.Schema.string().default("对指定 URL 图片生成图像描述。可传入 requirement（描述要求），系统会把该要求追加到图片描述提示词末尾。").description("按 URL 获取图像描述工具描述")
    }).description("图像描述工具"),
    imageService: import_koishi.Schema.object({
      model: import_koishi.Schema.dynamic("model").default("无").description("用于图片描述的多模态模型"),
      prompt: import_koishi.Schema.string().role("textarea").default(DEFAULT_IMAGE_PROMPT).description("图片描述提示词"),
      skipSticker: import_koishi.Schema.boolean().default(true).description("图片描述是否跳过表情包（sticker/mface），开启后仅保留图片占位，不调用多模态模型"),
      taskConcurrency: import_koishi.Schema.number().min(1).max(100).default(20).description("图片任务并发数（读取描述、发送下载共用）"),
      requestTimeoutSeconds: import_koishi.Schema.number().min(1).max(120).default(DEFAULT_IMAGE_REQUEST_TIMEOUT_SECONDS).description("下载图片请求超时时间（秒）")
    }).description("图片描述服务"),
    cacheService: import_koishi.Schema.object({
      enable: import_koishi.Schema.boolean().default(true).description("是否启用缓存。启用后同 message_id 会优先返回读取结果缓存，图片描述会按内容哈希缓存，减少重复请求"),
      ttlSeconds: import_koishi.Schema.number().min(60).max(30 * 24 * 60 * 60).default(DEFAULT_CACHE_TTL_SECONDS).description("缓存有效期（秒），默认 1 天"),
      storagePath: import_koishi.Schema.path({ filters: ["directory"] }).default(DEFAULT_CACHE_STORAGE_PATH).description("旧版本地缓存目录。插件启动前会检测并删除该目录"),
      cleanupIntervalSeconds: import_koishi.Schema.number().min(60).max(24 * 60 * 60).default(DEFAULT_CACHE_CLEANUP_INTERVAL_SECONDS).description("后台清理过期缓存的最小间隔（秒）")
    }).description("缓存服务")
  })
]);
var usage = `## chatluna-forward-msg
为 ChatLuna 提供 OneBot 合并转发消息的读取、发送、伪造发送与按 URL 描述图片工具，支持 NapCat 与 LLBot。

### 使用声明
**使用本插件即代表您已阅读并同意以下内容，如不同意，请立即卸载本插件：**
- 本插件中的伪造身份发送合并转发能力仅用于开发测试与娱乐场景。
- 使用者需自行确保符合当地法律法规与平台规则。
- 使用本插件造成的任何后果将由您个人承担，**包括但不限于账号被限制、封禁等**。

受平台服务端限制，本插件生成的合并转发并非完美，其缺陷可以被人轻易识破，平台也能检测出异常，请勿用于欺骗、冒充、骚扰或其他违法违规用途。

### 前置配置
需要通过 OneBot 适配器接入的 NapCat 或 LLBot，并在 \`protocolService\` 中选择对应实现；其他平台的会话中工具会直接返回错误。

使用前请确认已开启以下选项，否则本插件可能无法获取到合并转发所需的上下文信息：
- 在 \`chatluna\` 插件的“对话行为选项”中启用 \`attachForwardMsgIdToContext\`。
- 在 \`chatluna-character\` 插件的“对话设置”中启用 \`enableMessageId\`。`;
// Annotate the CommonJS export names for ESM import in node:
0 && (module.exports = {
  Config,
  apply,
  inject,
  name,
  usage
});

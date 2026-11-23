import {
  Activity,
  Ban,
  Check,
  CheckCircle,
  Clock,
  Copy,
  Edit3,
  Eye,
  EyeOff,
  Key,
  Loader2,
  Plus,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Trash2,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import Modal from "../components/Modal";
import api from "../api";

function formatTime(ts) {
  if (!ts) return "未使用";
  const d = new Date(ts * 1000);
  const pad = (x) => String(x).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

function formatTokens(n) {
  if (!n) return "0";
  if (n >= 1000000) return `${(n / 1000000).toFixed(1)}M`;
  if (n >= 1000) return `${(n / 1000).toFixed(1)}K`;
  return String(n);
}

function maskKey(key) {
  if (!key) return "";
  if (key.length <= 12) return `${key.slice(0, 4)}••••`;
  return `${key.slice(0, 8)}••••••••${key.slice(-4)}`;
}

async function copyTextSafe(text) {
  if (navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      /* fallback below */
    }
  }
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.top = "-9999px";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(ta);
    return ok;
  } catch {
    return false;
  }
}

export default function ApiKeys({ onViewKeyLogs }) {
  const [items, setItems] = useState([]);
  const [envLocked, setEnvLocked] = useState(false);
  const [loading, setLoading] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [busyId, setBusyId] = useState(null);
  const [message, setMessage] = useState(null);

  // 新建 Key 表单
  const [nameInput, setNameInput] = useState("");
  const [noteInput, setNoteInput] = useState("");
  const [customKeyInput, setCustomKeyInput] = useState("");
  const [showCustomKey, setShowCustomKey] = useState(false);

  // 列表展示状态
  const [revealedIds, setRevealedIds] = useState(() => new Set());
  const [copiedId, setCopiedId] = useState(null);

  // 编辑弹窗
  const [editing, setEditing] = useState(null); // { id, name, note }
  const [editSaving, setEditSaving] = useState(false);

  const loadKeys = useCallback(async () => {
    setLoading(true);
    try {
      const res = await api.get("/api-keys/list");
      setItems(res.data.items || []);
      setEnvLocked(Boolean(res.data.env_locked));
    } catch (err) {
      setMessage({ type: "error", text: err.response?.data?.detail || "加载 API Key 列表失败" });
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadKeys();
  }, [loadKeys]);

  const summary = useMemo(() => {
    let enabled = 0;
    let totalRequests = 0;
    let totalTokens = 0;
    for (const item of items) {
      if (item.enabled) enabled += 1;
      totalRequests += item.stats?.total_requests || 0;
      totalTokens += item.stats?.total_tokens || 0;
    }
    return {
      total: items.length,
      enabled,
      disabled: items.length - enabled,
      totalRequests,
      totalTokens,
    };
  }, [items]);

  const handleCreate = async (e) => {
    e.preventDefault();
    setSubmitting(true);
    try {
      const payload = {
        name: nameInput.trim(),
        note: noteInput.trim(),
        key_value: customKeyInput.trim() || null,
        enabled: true,
      };
      const res = await api.post("/api-keys/create", payload);
      const created = res.data.item;
      setNameInput("");
      setNoteInput("");
      setCustomKeyInput("");
      setShowCustomKey(false);
      await loadKeys();
      if (created?.id) {
        setRevealedIds((prev) => new Set(prev).add(created.id));
      }
      const copied = created?.key_value ? await copyTextSafe(created.key_value) : false;
      setMessage({
        type: "success",
        text: created?.key_value
          ? `已创建 Key「${created.name}」${copied ? "（已自动复制到剪贴板）" : ""}：\n${created.key_value}`
          : res.data.message || "创建成功",
      });
    } catch (err) {
      setMessage({ type: "error", text: err.response?.data?.detail || "创建 API Key 失败" });
    } finally {
      setSubmitting(false);
    }
  };

  const toggleReveal = (id) => {
    setRevealedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const handleCopy = async (item) => {
    const ok = await copyTextSafe(item.key_value);
    if (ok) {
      setCopiedId(item.id);
      setTimeout(() => setCopiedId((curr) => (curr === item.id ? null : curr)), 1500);
    } else {
      setMessage({ type: "error", text: "复制失败，请展开明文后手动复制" });
    }
  };

  const handleToggleEnabled = async (item) => {
    setBusyId(item.id);
    try {
      await api.post(`/api-keys/${item.id}/update`, { enabled: !item.enabled });
      await loadKeys();
    } catch (err) {
      setMessage({ type: "error", text: err.response?.data?.detail || "切换状态失败" });
    } finally {
      setBusyId(null);
    }
  };

  const handleSaveEdit = async (e) => {
    e.preventDefault();
    if (!editing) return;
    setEditSaving(true);
    try {
      await api.post(`/api-keys/${editing.id}/update`, {
        name: editing.name.trim(),
        note: editing.note.trim(),
      });
      setEditing(null);
      await loadKeys();
    } catch (err) {
      setMessage({ type: "error", text: err.response?.data?.detail || "保存失败" });
    } finally {
      setEditSaving(false);
    }
  };

  const handleDelete = async (item) => {
    if (!window.confirm(`确定删除 API Key「${item.name || maskKey(item.key_value)}」吗？\n删除后使用该 Key 的客户端将立即失去访问权限。`)) {
      return;
    }
    setBusyId(item.id);
    try {
      const res = await api.delete(`/api-keys/${item.id}`);
      setMessage({ type: "success", text: res.data.message || "已删除" });
      await loadKeys();
    } catch (err) {
      setMessage({ type: "error", text: err.response?.data?.detail || "删除失败" });
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div className="space-y-6">
      {message && (
        <Modal
          type={message.type}
          title={message.type === "success" ? "操作成功" : "操作失败"}
          onClose={() => setMessage(null)}
        >
          <span className="whitespace-pre-wrap break-all font-mono text-xs sm:text-sm">{message.text}</span>
        </Modal>
      )}

      {/* 统计概览 */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <div className="card p-4 flex items-center gap-3">
          <div className="p-2.5 bg-purple-600/20 rounded-lg">
            <Key size={20} className="text-purple-400" />
          </div>
          <div>
            <div className="text-xl font-bold">{summary.total}</div>
            <div className="text-xs text-gray-500">已分发 Key</div>
          </div>
        </div>
        <div className="card p-4 flex items-center gap-3">
          <div className="p-2.5 bg-green-600/20 rounded-lg">
            <ShieldCheck size={20} className="text-green-400" />
          </div>
          <div>
            <div className="text-xl font-bold text-green-400">{summary.enabled}</div>
            <div className="text-xs text-gray-500">启用中{summary.disabled > 0 ? `（停用 ${summary.disabled}）` : ""}</div>
          </div>
        </div>
        <div className="card p-4 flex items-center gap-3">
          <div className="p-2.5 bg-blue-600/20 rounded-lg">
            <Activity size={20} className="text-blue-400" />
          </div>
          <div>
            <div className="text-xl font-bold">{summary.totalRequests}</div>
            <div className="text-xs text-gray-500">累计请求</div>
          </div>
        </div>
        <div className="card p-4 flex items-center gap-3">
          <div className="p-2.5 bg-amber-600/20 rounded-lg">
            <Sparkles size={20} className="text-amber-400" />
          </div>
          <div>
            <div className="text-xl font-bold">{formatTokens(summary.totalTokens)}</div>
            <div className="text-xs text-gray-500">累计 Tokens</div>
          </div>
        </div>
      </div>

      {/* 新增 / 分发 API Key */}
      <div className="card">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-4 border-b border-dark-700 pb-3">
          <div>
            <h3 className="text-base font-semibold text-purple-400 flex items-center gap-2">
              <Plus size={18} />
              分发新 API Key
            </h3>
            <p className="text-xs text-gray-500 mt-1">
              新增、停用、修改即时生效，无需重启容器。留空密钥输入框将自动生成高强度 <code className="text-gray-300">sk-</code> Key。
            </p>
          </div>
          <button
            type="button"
            onClick={loadKeys}
            disabled={loading}
            className="btn btn-secondary text-xs px-3 py-1.5 flex items-center gap-1.5"
          >
            <RefreshCw size={14} className={loading ? "animate-spin" : ""} />
            刷新
          </button>
        </div>

        <form onSubmit={handleCreate} className="space-y-3">
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            <div>
              <label className="block text-xs font-medium text-gray-400 mb-1">名称 / 分发对象</label>
              <input
                type="text"
                value={nameInput}
                onChange={(e) => setNameInput(e.target.value)}
                placeholder="例如：Claude Code / 好友A / 测试环境"
                className="w-full px-3 py-2 bg-dark-800 border border-dark-600 rounded-lg text-sm text-white placeholder-gray-500"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-gray-400 mb-1">自定义密钥（可选）</label>
              <div className="relative">
                <input
                  type={showCustomKey ? "text" : "password"}
                  value={customKeyInput}
                  onChange={(e) => setCustomKeyInput(e.target.value)}
                  placeholder="留空自动生成 sk-..."
                  className="w-full px-3 py-2 pr-9 bg-dark-800 border border-dark-600 rounded-lg text-sm text-white placeholder-gray-500 font-mono"
                />
                <button
                  type="button"
                  onClick={() => setShowCustomKey((v) => !v)}
                  className="absolute right-2.5 top-1/2 -translate-y-1/2 text-gray-400 hover:text-gray-200"
                  title={showCustomKey ? "隐藏" : "显示"}
                >
                  {showCustomKey ? <EyeOff size={15} /> : <Eye size={15} />}
                </button>
              </div>
            </div>
            <div>
              <label className="block text-xs font-medium text-gray-400 mb-1">备注说明（可选）</label>
              <input
                type="text"
                value={noteInput}
                onChange={(e) => setNoteInput(e.target.value)}
                placeholder="用途、客户端或发放日期"
                className="w-full px-3 py-2 bg-dark-800 border border-dark-600 rounded-lg text-sm text-white placeholder-gray-500"
              />
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
            {envLocked ? (
              <span className="text-xs text-gray-500">
                环境变量 <code className="text-gray-400">API_PASSWORD</code> 中的历史 Key 已自动同步；如需彻底吊销环境变量 Key，请点击其右侧“禁用”。
              </span>
            ) : (
              <span className="text-xs text-gray-500">支持 OpenAI / Gemini / Claude 全部兼容端点认证。</span>
            )}
            <button
              type="submit"
              disabled={submitting}
              className="btn btn-primary text-sm flex items-center gap-1.5 disabled:opacity-50"
            >
              {submitting ? <Loader2 size={15} className="animate-spin" /> : <Plus size={15} />}
              {customKeyInput.trim() ? "添加指定 Key" : "生成并分发 Key"}
            </button>
          </div>
        </form>
      </div>

      {/* Key 列表 */}
      {loading ? (
        <div className="flex items-center justify-center py-12">
          <Loader2 className="animate-spin text-purple-500" size={28} />
        </div>
      ) : items.length === 0 ? (
        <div className="card p-8 text-center text-gray-500">暂无 API Key，请先上方生成分发</div>
      ) : (
        <div className="space-y-3">
          {items.map((item) => {
            const revealed = revealedIds.has(item.id);
            const isBusy = busyId === item.id;
            const st = item.stats || {};
            return (
              <div
                key={item.id}
                className={`card p-4 transition-colors ${
                  item.enabled ? "border-dark-700" : "border-red-500/30 bg-dark-900/60 opacity-85"
                }`}
              >
                <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
                  <div className="min-w-0 flex-1 space-y-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-base font-semibold text-white">
                        {item.name || `Key #${item.id}`}
                      </span>
                      <span
                        className={`text-xs px-2 py-0.5 rounded border ${
                          item.enabled
                            ? "bg-green-500/10 text-green-400 border-green-500/30"
                            : "bg-red-500/10 text-red-400 border-red-500/30"
                        }`}
                      >
                        {item.enabled ? "启用中" : "已禁用"}
                      </span>
                      {item.from_env && (
                        <span className="text-xs px-2 py-0.5 rounded bg-amber-500/10 text-amber-400 border border-amber-500/30">
                          环境变量同步
                        </span>
                      )}
                      {item.note && (
                        <span className="text-xs text-gray-400 truncate max-w-md" title={item.note}>
                          · {item.note}
                        </span>
                      )}
                    </div>

                    {/* Key 密文/明文与复制 */}
                    <div className="flex flex-wrap items-center gap-2">
                      <code className="px-2.5 py-1 rounded bg-dark-800 border border-dark-600 text-xs sm:text-sm font-mono text-purple-300 break-all">
                        {revealed ? item.key_value : maskKey(item.key_value)}
                      </code>
                      <button
                        type="button"
                        onClick={() => toggleReveal(item.id)}
                        className="p-1.5 rounded-lg bg-dark-800 hover:bg-dark-700 text-gray-400 hover:text-white transition-colors"
                        title={revealed ? "隐藏明文" : "查看明文"}
                      >
                        {revealed ? <EyeOff size={14} /> : <Eye size={14} />}
                      </button>
                      <button
                        type="button"
                        onClick={() => handleCopy(item)}
                        className="px-2.5 py-1 rounded-lg bg-dark-800 hover:bg-dark-700 text-xs text-gray-300 hover:text-white flex items-center gap-1 transition-colors"
                      >
                        {copiedId === item.id ? <Check size={13} className="text-green-400" /> : <Copy size={13} />}
                        {copiedId === item.id ? "已复制" : "复制"}
                      </button>
                    </div>

                    {/* 统计信息 */}
                    <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-gray-500">
                      <span>请求: <strong className="text-gray-300">{st.total_requests || 0}</strong></span>
                      <span>成功: <strong className="text-green-400">{st.success_count || 0}</strong></span>
                      <span>失败: <strong className={st.error_count ? "text-red-400" : "text-gray-400"}>{st.error_count || 0}</strong></span>
                      <span>Tokens: <strong className="text-gray-300">{formatTokens(st.total_tokens || 0)}</strong></span>
                      <span className="flex items-center gap-1">
                        <Clock size={12} />
                        最后使用: {formatTime(item.last_used_at)}
                      </span>
                      <span>创建于: {formatTime(item.created_at)}</span>
                    </div>
                  </div>

                  {/* 操作按钮 */}
                  <div className="flex flex-wrap items-center gap-2 shrink-0">
                    {onViewKeyLogs && (
                      <button
                        type="button"
                        onClick={() => onViewKeyLogs(item)}
                        className="btn btn-secondary text-xs px-3 py-1.5 flex items-center gap-1"
                      >
                        <Activity size={13} />
                        调用日志
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => setEditing({ id: item.id, name: item.name || "", note: item.note || "" })}
                      className="btn btn-secondary text-xs px-3 py-1.5 flex items-center gap-1"
                    >
                      <Edit3 size={13} />
                      备注
                    </button>
                    <button
                      type="button"
                      disabled={isBusy}
                      onClick={() => handleToggleEnabled(item)}
                      className={`btn text-xs px-3 py-1.5 flex items-center gap-1 disabled:opacity-50 ${
                        item.enabled ? "btn-secondary hover:text-amber-300" : "bg-green-600 hover:bg-green-700 text-white"
                      }`}
                    >
                      {isBusy ? (
                        <Loader2 size={13} className="animate-spin" />
                      ) : item.enabled ? (
                        <Ban size={13} />
                      ) : (
                        <CheckCircle size={13} />
                      )}
                      {item.enabled ? "禁用" : "启用"}
                    </button>
                    <button
                      type="button"
                      disabled={isBusy || item.from_env}
                      onClick={() => handleDelete(item)}
                      title={item.from_env ? "环境变量中的历史 Key 不可直接删除，请使用禁用" : "删除该 Key"}
                      className="btn btn-danger text-xs px-3 py-1.5 flex items-center gap-1 disabled:opacity-40 disabled:cursor-not-allowed"
                    >
                      <Trash2 size={13} />
                      删除
                    </button>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* 编辑名称/备注弹窗 */}
      {editing && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/60" onClick={() => setEditing(null)}>
          <div className="card max-w-md w-full" onClick={(e) => e.stopPropagation()}>
            <h3 className="text-base font-semibold text-purple-400 mb-4">编辑 Key 信息</h3>
            <form onSubmit={handleSaveEdit} className="space-y-4">
              <div>
                <label className="block text-xs font-medium text-gray-400 mb-1">名称 / 分发对象</label>
                <input
                  type="text"
                  value={editing.name}
                  onChange={(e) => setEditing((prev) => ({ ...prev, name: e.target.value }))}
                  className="w-full px-3 py-2 bg-dark-800 border border-dark-600 rounded-lg text-sm text-white"
                  required
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-gray-400 mb-1">备注</label>
                <textarea
                  rows={3}
                  value={editing.note}
                  onChange={(e) => setEditing((prev) => ({ ...prev, note: e.target.value }))}
                  className="w-full px-3 py-2 bg-dark-800 border border-dark-600 rounded-lg text-sm text-white"
                  placeholder="用途说明..."
                />
              </div>
              <div className="flex justify-end gap-2">
                <button type="button" onClick={() => setEditing(null)} className="btn btn-secondary text-xs px-4 py-1.5">
                  取消
                </button>
                <button type="submit" disabled={editSaving} className="btn btn-primary text-xs px-4 py-1.5 flex items-center gap-1.5">
                  {editSaving && <Loader2 size={13} className="animate-spin" />}
                  保存
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}

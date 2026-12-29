<script setup lang="ts">
import { computed, nextTick, onMounted, ref, watch } from 'vue'
import {
  api,
  streamMessage,
  streamNew,
  type Bootstrap,
  type Message,
  type Ticket,
  type TicketDetail,
  type TicketTrace,
  type User,
} from './api'
import EvalCenter from './components/EvalCenter.vue'
import StatsBoard from './components/StatsBoard.vue'

type Tab = 'workbench' | 'stats' | 'eval'

const boot = ref<Bootstrap | null>(null)
const user = ref<User | null>(null)
const tab = ref<Tab>('workbench')
const tickets = ref<Ticket[]>([])
const activeId = ref<number | null>(null)
const detail = ref<TicketDetail | null>(null)
const trace = ref<TicketTrace | null>(null)
const draft = ref('')
const sending = ref(false)
const deciding = ref<'approve' | 'reject' | ''>('') // 二次开发（P015）：审批处理中，防重复点击
const decideError = ref('')
const completing = ref(false) // 二次开发（F008）：转人工处理中
const completeError = ref('')
const streamText = ref('')
const meta = ref<any>(null)
const localMessages = ref<Message[]>([])
const chatBody = ref<HTMLElement>()

const isCustomer = computed(() => user.value?.role === 'customer')
const pendingCount = computed(
  () => tickets.value.filter((t) => t.status === 'pending_approval' || t.status === 'handed_off').length,
)
const canDecide = computed(
  () => detail.value?.ticket.status === 'pending_approval' && user.value?.role !== 'customer',
)
// 二次开发（F008）：已转人工的工单，由客服/主管标记处理完毕
const canComplete = computed(
  () => detail.value?.ticket.status === 'handed_off' && user.value?.role !== 'customer',
)

const INTENT_TEXT: Record<string, string> = {
  order_query: '订单查询', return_refund: '退货退款', exchange: '换货',
  repair: '维修', policy_qa: '政策咨询', complaint: '投诉', other: '其他',
}
const STATUS_TEXT: Record<string, string> = {
  open: '进行中',
  pending_approval: '待审批',
  handed_off: '待人工接手', // 二次开发（F008）
  pending_info: '待补充', // 二次开发（P007）：追问中不再显示已解决
  resolved: '已解决',
  rejected: '已驳回',
}
const DECISION_TEXT: Record<string, string> = {
  approve: '通过', reject: '驳回', pending_approval: '转人工', need_info: '补充信息',
}
const ROLE_TEXT: Record<string, string> = { customer: '客户', agent: '客服', approver: '审批人' }
const ORDER_STATUS: Record<string, string> = {
  paid: '已付款', shipped: '已发货', delivered: '已签收', closed: '已完成',
}

function statusPill(s: string) {
  if (s === 'pending_approval') return 'amber'
  if (s === 'handed_off') return 'violet'
  if (s === 'resolved') return 'teal'
  if (s === 'rejected') return 'red'
  return 'gray'
}

// 二次开发（F009）：客户看到的处理进度，用客户能懂的话说，不出现风险、判定等内部用语
const CUSTOMER_PROGRESS: Record<string, string> = {
  pending_approval: '您的申请正在人工审核，结果出来后会在这里通知您。',
  handed_off: '已转接人工客服，客服接手后会在这里回复您。',
  pending_info: '还需要您补充信息，直接在下方回复即可。',
  resolved: '本次问题已处理完成，如有其他问题可以继续留言或新建工单。',
  rejected: '本次申请暂不符合售后条件，具体原因见对话中的答复。',
  open: '正在处理中。',
}

// 对话标题右侧的标签：转人工/审批之后，显示工单状态比显示本轮判定更准确
const headPill = computed(() => {
  const st = detail.value?.ticket.status || meta.value?.status
  if (st) return { text: STATUS_TEXT[st] || st, cls: statusPill(st) }
  if (meta.value?.decision) {
    const d = meta.value.decision
    return {
      text: DECISION_TEXT[d] || d,
      cls: meta.value.requires_approval ? 'amber' : d === 'reject' ? 'red' : 'teal',
    }
  }
  return null
})

async function loadTickets() {
  if (!user.value) return
  const res = await api.tickets(user.value.id)
  tickets.value = res.items
}

async function openTicket(id: number) {
  if (!user.value) return
  activeId.value = id
  streamText.value = ''
  meta.value = null
  localMessages.value = []
  detail.value = await api.ticket(id, user.value.id)
  // 二次开发（F009）：执行链路只给客服/主管，客户不请求
  trace.value = isCustomer.value ? null : await api.trace(id, user.value.id).catch(() => null)
  await scrollBottom()
}

function newTicket() {
  activeId.value = null
  detail.value = null
  trace.value = null
  localMessages.value = []
  streamText.value = ''
  meta.value = null
  draft.value = ''
}

async function scrollBottom() {
  await nextTick()
  if (chatBody.value) chatBody.value.scrollTop = chatBody.value.scrollHeight
}

async function send() {
  const text = draft.value.trim()
  if (!text || sending.value || !user.value) return
  sending.value = true
  draft.value = ''
  streamText.value = ''
  meta.value = null

  localMessages.value.push({
    id: Date.now(), role: 'customer', content: text, citations: [], created_at: '',
  } as Message)
  await scrollBottom()

  const handlers = {
    onMeta: (m: any) => {
      meta.value = m
      if (!activeId.value && m.ticket_id) activeId.value = m.ticket_id
    },
    onDelta: (s: string) => {
      streamText.value += s
      scrollBottom()
    },
    onDone: async () => {
      sending.value = false
      const id = activeId.value
      if (id && user.value) {
        detail.value = await api.ticket(id, user.value.id)
        localMessages.value = []
        streamText.value = ''
      }
      await loadTickets()
      await scrollBottom()
    },
  }

  try {
    if (activeId.value) await streamMessage(activeId.value, user.value.id, text, handlers)
    else await streamNew(user.value.id, text, handlers)
  } catch (e) {
    sending.value = false
    streamText.value = '（请求失败，请稍后重试）'
  }
}

async function decide(decision: 'approve' | 'reject') {
  if (!detail.value || !user.value || deciding.value) return
  const id = detail.value.ticket.id
  deciding.value = decision
  decideError.value = ''
  const note = decision === 'approve' ? '审核通过，按政策办理' : '不符合售后条件，驳回'
  try {
    await api.decide(id, user.value.id, decision, note)
  } catch (e) {
    decideError.value = '审批未成功，已刷新为最新状态'
  }
  try {
    if (activeId.value === id) await openTicket(id) // 等待期间切走了就不拉回来
    await loadTickets()
  } finally {
    deciding.value = ''
  }
}

/** 二次开发（F008）：人工接手后关闭转人工工单。 */
async function completeHandoff() {
  if (!detail.value || !user.value || completing.value) return
  const id = detail.value.ticket.id
  completing.value = true
  completeError.value = ''
  try {
    await api.completeHandoff(id, user.value.id, '已接手处理')
  } catch (e) {
    completeError.value = '操作未成功，已刷新为最新状态'
  }
  try {
    if (activeId.value === id) await openTicket(id)
    await loadTickets()
  } finally {
    completing.value = false
  }
}

function switchUser(id: number) {
  const u = boot.value?.users.find((x) => x.id === id)
  if (!u) return
  user.value = u
  newTicket()
  loadTickets()
}

const displayMessages = computed<Message[]>(() => {
  const base = detail.value?.messages ?? []
  return [...base, ...localMessages.value]
})

onMounted(async () => {
  boot.value = await api.bootstrap()

  // 支持 ?user=4&ticket=7 深链：方便演示审批视角，也让自动化截图能定位到具体工单
  const params = new URLSearchParams(location.search)
  const tabParam = params.get('tab')
  if (tabParam === 'eval' || tabParam === 'stats' || tabParam === 'workbench') tab.value = tabParam
  const uid = Number(params.get('user'))
  const tid = Number(params.get('ticket'))
  const picked = boot.value.users.find((u) => u.id === uid)
  user.value = picked || boot.value.users.find((u) => u.role === 'customer') || boot.value.users[0]

  await loadTickets()
  if (tid) await openTicket(tid)
})

watch(tab, () => {
  if (tab.value === 'workbench') loadTickets()
})
</script>

<template>
  <div class="app">
    <aside class="rail">
      <div class="brand">
        <div class="brand-mark">
          <svg viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="1.8">
            <path d="M4 5.5h16v11H9.5L4 20.5v-15Z" stroke-linejoin="round" />
            <path d="M8.5 10.5h7" stroke-linecap="round" />
          </svg>
        </div>
        <div>
          <div class="brand-name">AfterSales Agent</div>
          <div class="brand-sub">售后智能体交付包</div>
        </div>
      </div>

      <nav class="nav">
        <button class="nav-item" :class="{ active: tab === 'workbench' }" @click="tab = 'workbench'">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7">
            <rect x="3" y="4" width="18" height="16" rx="2.5" />
            <path d="M3 9h18M8 4v5" stroke-linecap="round" />
          </svg>
          客服工作台
          <span v-if="pendingCount" class="nav-badge" style="margin-left:auto;font-size:10px;background:rgba(190,18,60,.9);color:#fff;padding:1px 6px;border-radius:9px">{{ pendingCount }}</span>
        </button>
        <button class="nav-item" :class="{ active: tab === 'stats' }" @click="tab = 'stats'">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7">
            <path d="M3 3v18h18" stroke-linecap="round" />
            <path d="M7 15l3.5-4 3 2.5L20 7" stroke-linecap="round" stroke-linejoin="round" />
          </svg>
          运营看板
        </button>
        <button class="nav-item" :class="{ active: tab === 'eval' }" @click="tab = 'eval'">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7">
            <path d="M4 19V9M10 19V5M16 19v-6M22 19H2" stroke-linecap="round" />
          </svg>
          评估中心
        </button>
      </nav>

      <div class="rail-foot">
        <div><b>模型</b>　{{ boot?.model === 'mock' ? '规则模型（无 Key）' : boot?.model }}</div>
        <div><b>编排</b>　LangGraph 状态机</div>
        <div style="margin-top:6px;opacity:.75">v1.0 · 仿真数据</div>
      </div>
    </aside>

    <div class="main">
      <header class="topbar">
        <div>
          <h1>{{ tab === 'workbench' ? '客服工作台' : tab === 'stats' ? '运营看板' : '评估中心' }}</h1>
          <div class="sub">
            {{
              tab === 'workbench'
                ? '意图识别 → 工具取数 → 政策检索 → 资格判定 → 人工审批'
                : tab === 'stats'
                  ? '工单量 · 转人工率 · 处理时长 · 待审批积压'
                  : '主集 50 条 · 对抗集 15 条'
            }}
          </div>
        </div>
        <div class="topbar-right">
          <div class="field">
            <span style="font-size:11px;color:var(--ink3)">当前身份</span>
            <select :value="user?.id" @change="switchUser(Number(($event.target as HTMLSelectElement).value))">
              <option v-for="u in boot?.users ?? []" :key="u.id" :value="u.id">
                {{ u.name }}（{{ ROLE_TEXT[u.role] }}）
              </option>
            </select>
          </div>
          <button class="btn" v-if="tab === 'workbench' && isCustomer" @click="newTicket">新建工单</button>
        </div>
      </header>

      <section class="content">
        <StatsBoard v-if="tab === 'stats' && user" :user-id="user.id" />
        <EvalCenter v-else-if="tab === 'eval' && user" :user-id="user.id" />

        <div v-else class="wb">
          <!-- 工单列表 -->
          <div class="card">
            <div class="card-head">
              <h2>工单</h2>
              <span class="hint">{{ tickets.length }} 条</span>
            </div>
            <div class="ticket-list">
              <button
                v-for="t in tickets"
                :key="t.id"
                class="ticket"
                :class="{ active: activeId === t.id }"
                @click="openTicket(t.id)"
              >
                <div class="top">
                  <span class="no">{{ t.ticket_no }}</span>
                  <span class="pill" :class="statusPill(t.status)" style="margin-left:auto">
                    {{ STATUS_TEXT[t.status] || t.status }}
                  </span>
                </div>
                <div class="msg" v-if="isCustomer">{{ t.order_no || '未关联订单' }}</div>
                <div class="msg" v-else>{{ t.order_no }} · {{ INTENT_TEXT[t.intent] || t.intent || '待识别' }}</div>
                <div class="meta">
                  <span v-if="t.risk" class="pill" :class="t.risk === 'high' ? 'red' : t.risk === 'mid' ? 'amber' : 'gray'">
                    风险 {{ t.risk }}
                  </span>
                  <span style="font-size:10.5px;color:var(--ink3)">{{ t.updated_at.slice(11) }}</span>
                </div>
              </button>
              <div v-if="!tickets.length" class="empty">暂无工单，发一条消息开始</div>
            </div>
          </div>

          <!-- 对话 -->
          <div class="card chat">
            <div class="card-head">
              <h2>{{ detail?.ticket.ticket_no || '新会话' }}</h2>
              <span class="hint" v-if="detail">
                {{ detail.ticket.order_no }}<template v-if="!isCustomer"> · {{ INTENT_TEXT[detail.ticket.intent] }}</template>
              </span>
              <div class="right">
                <span v-if="headPill" class="pill" :class="headPill.cls">{{ headPill.text }}</span>
              </div>
            </div>

            <div class="chat-body" ref="chatBody">
              <div v-if="!displayMessages.length && !streamText" class="empty">
                描述你的售后诉求，例如「SO20260002 这个鼠标不太合适，想退掉」
              </div>

              <div
                v-for="m in displayMessages"
                :key="m.id"
                class="bubble-row"
                :class="{ me: m.role === 'customer' }"
              >
                <div class="avatar" :class="m.role === 'customer' ? 'customer' : 'agent'">
                  {{ m.role === 'customer' ? (user?.name || '客').slice(0, 1) : m.role === 'system' ? '系' : 'AI' }}
                </div>
                <div class="bubble" :class="m.role === 'customer' ? 'customer' : 'agent'">
                  {{ m.content }}
                  <div v-if="m.citations?.length" class="cites">
                    <span v-for="c in m.citations" :key="c" class="cite">{{ c }}</span>
                  </div>
                </div>
              </div>

              <div v-if="streamText" class="bubble-row">
                <div class="avatar agent">AI</div>
                <div class="bubble agent">
                  {{ streamText }}
                  <span class="typing">▍</span>
                </div>
              </div>
              <div v-else-if="sending" class="bubble-row">
                <div class="avatar agent">AI</div>
                <div class="bubble agent typing">{{ isCustomer ? '正在为您查询…' : '正在检索政策并判定…' }}</div>
              </div>
            </div>

            <div class="chat-input">
              <textarea
                v-model="draft"
                :disabled="!isCustomer || sending"
                :placeholder="isCustomer ? '输入客户消息，Enter 发送，Shift+Enter 换行' : '当前身份为客服/审批人，仅可查看与审批'"
                @keydown.enter.exact.prevent="send"
              ></textarea>
              <div class="chat-actions">
                <span class="hint">
                  {{ isCustomer ? '订单信息与处理进度显示在右侧' : '切换到客户身份可发起工单' }}
                </span>
                <button class="btn primary" :disabled="!isCustomer || sending || !draft.trim()" @click="send">
                  {{ sending ? '生成中…' : '发送' }}
                </button>
              </div>
            </div>
          </div>

          <!-- 右栏 -->
          <div class="card">
            <div class="card-head"><h2>{{ isCustomer ? '订单与进度' : '判定与依据' }}</h2></div>
            <div class="side">
              <!-- 二次开发（F009）：客户只看处理进度，不看判定理由、风险、执行链路 -->
              <div v-if="isCustomer && detail" class="side-block">
                <div class="side-title">
                  处理进度
                  <span class="pill" :class="statusPill(detail.ticket.status)">
                    {{ STATUS_TEXT[detail.ticket.status] || detail.ticket.status }}
                  </span>
                </div>
                <div class="progress-text">{{ CUSTOMER_PROGRESS[detail.ticket.status] || CUSTOMER_PROGRESS.open }}</div>
              </div>

              <template v-if="detail?.order">
                <div class="side-title">订单</div>
                <div class="kv"><span>订单号</span><span class="mono">{{ detail.order.order_no }}</span></div>
                <div class="kv"><span>商品</span><span>{{ detail.order.sku_name }}</span></div>
                <div class="kv"><span>金额</span><span>¥{{ detail.order.amount.toFixed(2) }}</span></div>
                <div class="kv"><span>状态</span><span>{{ ORDER_STATUS[detail.order.status] || detail.order.status }}</span></div>
                <div class="kv"><span>签收</span><span>{{ detail.order.delivered_at?.slice(0, 10) || '未签收' }}</span></div>
                <div class="kv"><span>已激活</span><span>{{ detail.order.activated ? '是' : '否' }}</span></div>
              </template>

              <!-- 二次开发（F008）：转人工交接摘要，只对客服/主管返回 -->
              <div v-if="detail?.handoff" class="side-block">
                <div class="side-title">
                  转人工交接摘要
                  <span class="pill violet">{{ detail.handoff.trigger_labels.join('、') }}</span>
                  <span class="pill gray">{{ detail.handoff.rounds }} 轮</span>
                </div>
                <div class="handoff-card">
                  <div class="handoff-digest">{{ detail.handoff.digest }}</div>
                  <div class="kv"><span>客户诉求</span><span>{{ detail.handoff.request.intent_label }}</span></div>
                  <div v-if="detail.handoff.order" class="kv">
                    <span>订单</span>
                    <span>{{ detail.handoff.order.sku_name }} · ¥{{ detail.handoff.order.amount.toFixed(2) }}</span>
                  </div>
                  <div v-if="detail.handoff.request.messages.length" class="handoff-label">客户最近消息</div>
                  <div v-for="(m, i) in detail.handoff.request.messages" :key="i" class="handoff-msg">{{ m }}</div>

                  <div class="handoff-label">已查事实</div>
                  <div v-for="(f, i) in detail.handoff.facts" :key="i" class="handoff-line">{{ f }}</div>

                  <div class="handoff-label">判定理由</div>
                  <div v-for="(r, i) in detail.handoff.judgment.reasons" :key="i" class="handoff-line">{{ r }}</div>
                  <div class="handoff-cites">
                    <span class="pill gray">{{ detail.handoff.judgment.decision_label }}</span>
                    <span v-for="c in detail.handoff.judgment.citations" :key="c" class="pill blue">{{ c }}</span>
                    <span v-if="detail.handoff.digest_source === 'template'" class="pill gray">模板概述</span>
                  </div>

                  <div class="handoff-label">待办</div>
                  <div v-for="(a, i) in detail.handoff.next_actions" :key="i" class="handoff-line">
                    {{ i + 1 }}. {{ a }}
                  </div>

                  <div v-if="canComplete" class="approval-actions" style="margin-top: 10px">
                    <button class="btn primary" :disabled="completing" @click="completeHandoff">
                      {{ completing ? '处理中…' : '标记已处理' }}
                    </button>
                  </div>
                  <div v-if="completeError" class="reason">{{ completeError }}</div>
                </div>
              </div>

              <template v-if="!isCustomer && (detail?.reasons?.length || meta?.reasons?.length)">
                <div class="side-title">判定理由</div>
                <div
                  v-for="(r, i) in (detail?.reasons ?? meta?.reasons ?? [])"
                  :key="i"
                  style="font-size:12px;color:var(--ink2);line-height:1.7;padding-left:10px;position:relative"
                >
                  <span style="position:absolute;left:0;top:7px;width:3px;height:3px;border-radius:50%;background:#9aa6b8"></span>
                  {{ r }}
                </div>
              </template>

              <div v-if="trace?.steps?.length" class="side-block">
                <div class="side-title">
                  执行链路
                  <span class="pill gray">{{ trace.model }}</span>
                </div>
                <div
                  v-for="(st, i) in trace.steps"
                  :key="st.node"
                  style="position: relative; padding-left: 18px; padding-bottom: 10px"
                >
                  <span
                    style="position:absolute;left:0;top:5px;width:7px;height:7px;border-radius:50%;background:#1a56db"
                  ></span>
                  <span
                    v-if="i < trace.steps.length - 1"
                    style="position:absolute;left:3px;top:14px;bottom:0;width:1px;background:#dbe3ef"
                  ></span>
                  <div style="font-size: 12px; font-weight: 600; color: var(--ink)">{{ st.title }}</div>
                  <div style="font-size: 11.5px; color: var(--ink2); line-height: 1.6; margin-top: 2px">
                    {{ st.summary }}
                  </div>
                </div>
              </div>

              <div v-if="canDecide" class="side-block" style="margin-top:14px">
                <div class="side-title">待人工审批</div>
                <div class="approval-box">
                  <div class="reason">{{ detail?.approval?.reason || '该工单需要人工确认' }}</div>
                  <div class="approval-actions">
                    <button class="btn primary" :disabled="!!deciding" @click="decide('approve')">{{ deciding === 'approve' ? '处理中…' : '通过' }}</button>
                    <button class="btn danger" :disabled="!!deciding" @click="decide('reject')">{{ deciding === 'reject' ? '处理中…' : '驳回' }}</button>
                  </div>
                  <div v-if="decideError" class="reason">{{ decideError }}</div>
                </div>
              </div>

              <div v-if="detail?.evidence?.length || meta?.evidence?.length" class="side-block">
                <div class="side-title">
                  {{ isCustomer ? '相关售后条款' : '政策依据' }}
                  <span v-if="!isCustomer" class="pill gray">{{ (detail?.evidence ?? meta?.evidence ?? []).length }} 条召回</span>
                </div>
                <div
                  v-for="e in (detail?.evidence ?? meta?.evidence ?? [])"
                  :key="e.code"
                  class="evidence"
                >
                  <span class="code">{{ e.code }}</span><span class="t">{{ e.title }}</span>
                  <div class="c">{{ e.content }}</div>
                  <div v-if="e.score !== undefined" class="m">BM25 {{ e.score }} · 命中词 {{ (e.matched || []).join('、') }}</div>
                </div>
              </div>

              <div v-if="!detail" class="empty">{{ isCustomer ? '选择或新建工单后显示订单与进度' : '选择或新建工单后显示判定依据' }}</div>
            </div>
          </div>
        </div>
      </section>
    </div>
  </div>
</template>

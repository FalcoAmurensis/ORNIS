const $ = (id) => document.getElementById(id);
const titles = {
  overview: "관측 개요",
  observations: "관측 기록",
  devices: "장비 상태",
  models: "모델 레지스트리",
  deployment: "모델 배포",
};
const reviewNames = {
  pending: "검수 대기",
  approved: "승인",
  corrected: "종 수정",
  misclassified: "오분류",
  non_bird: "비조류",
};
const deployNames = {
  pending: "대기",
  downloading: "다운로드 중",
  validating: "검증 중",
  activating: "적용 중",
  active: "활성",
  failed: "실패",
  rolled_back: "이전 모델 복구",
};
let token = "",
  route = "",
  epoch = 0,
  offset = 0,
  species = [],
  devices = [],
  models = [];
const limit = 12;
const clock = new Intl.DateTimeFormat("ko-KR", {
  dateStyle: "medium",
  timeStyle: "medium",
});
const localTime = (s) => (s ? clock.format(new Date(s)) : "기록 없음");
const percent = (n) => (n == null ? "—" : (n * 100).toFixed(1) + "%");
const roleLabel = (item, role) =>
  item[role + "_id"] && item[role + "_version"]
    ? item[role + "_id"] + "@" + item[role + "_version"]
    : "미보고";
const speciesName = (id) =>
  id == null
    ? "종 미확정"
    : species.find((s) => s.species_id === id)?.name || id;
function el(tag, value, cls) {
  const node = document.createElement(tag);
  if (value != null) node.textContent = value;
  if (cls) node.className = cls;
  return node;
}
function note(id, msg = "") {
  $(id).textContent = msg;
  $(id).hidden = !msg;
}
function guard(fn, target = "notice") {
  return async (...args) => {
    try {
      await fn(...args);
    } catch (e) {
      note(target, e.message);
    }
  };
}
function credentials() {
  return new Promise((resolve) => {
    const dialog = $("credential"),
      field = dialog.querySelector("input");
    field.value = token;
    dialog.returnValue = "";
    dialog.addEventListener(
      "close",
      () => {
        if (dialog.returnValue === "save") token = field.value.trim();
        field.value = "";
        resolve(dialog.returnValue === "save" && !!token);
      },
      { once: true },
    );
    dialog.showModal();
    field.focus();
  });
}
async function api(path, options = {}) {
  const headers = new Headers(options.headers);
  if (options.auth || (options.method && options.method !== "GET")) {
    if (!token && !(await credentials()))
      throw Error("저장하려면 API 토큰을 입력하세요.");
    headers.set("Authorization", "Bearer " + token);
  }
  if (options.body && !(options.body instanceof FormData)) {
    headers.set("Content-Type", "application/json");
    options.body = JSON.stringify(options.body);
  }
  const response = await fetch("/api/v1/" + path, {
    ...options,
    headers,
    cache: "no-store",
  });
  if (!response.ok) {
    const info = await response.json().catch(() => ({}));
    if (response.status === 401 || response.status === 403) {
      token = "";
      throw Error("인증에 실패했습니다. 서버의 API 토큰을 확인하세요.");
    }
    const detail = info.detail;
    throw Error(
      typeof detail === "string"
        ? detail
        : "요청 실패 (" +
            response.status +
            ") " +
            (detail ? JSON.stringify(detail) : ""),
    );
  }
  return response.json();
}
function empty(msg) {
  return el("p", msg, "empty");
}
function chip(text, warning = false) {
  return el("span", text, warning ? "chip attention" : "chip");
}
function facts(pairs) {
  const dl = el("dl", null, "state");
  for (const [label, value] of pairs)
    dl.append(el("dt", label), el("dd", value ?? "미보고"));
  return dl;
}
function option(select, value, name) {
  select.add(new Option(name, value));
}
function choices(select, items, first) {
  const current = select.value;
  select.replaceChildren();
  if (first) option(select, "", first);
  for (const [key, name] of items) option(select, key, name);
  if ([...select.options].some((o) => o.value === current))
    select.value = current;
}
function card(item) {
  const button = el("button", null, "card"),
    img = el("img"),
    body = el("div", null, "card-body"),
    title = el("div", null, "card-title");
  button.type = "button";
  img.src = item.image_url;
  img.alt = "관측 대표 이미지";
  img.loading = "lazy";
  title.append(
    el("strong", speciesName(item.predicted_species_id)),
    chip(
      reviewNames[item.review_status] || item.review_status,
      item.review_status === "pending",
    ),
  );
  body.append(
    title,
    el("span", localTime(item.started_at)),
    el("span", item.device_id + " · " + percent(item.confidence), "meta"),
    el(
      "span",
      "Detector " +
        roleLabel(item, "detector") +
        " · Classifier " +
        roleLabel(item, "classifier"),
      "meta",
    ),
  );
  button.append(img, body);
  button.onclick = guard(() => observation(item.observation_id));
  return button;
}
function cards(id, items) {
  $(id).replaceChildren(
    ...(items.length
      ? items.map(card)
      : [empty("조건에 맞는 관측이 없습니다.")]),
  );
}
function openDetail(title) {
  $("detail-title").textContent = title;
  $("detail-content").replaceChildren();
  note("detail-notice");
  if (!$("detail").open) $("detail").showModal();
  return $("detail-content");
}
async function observation(id) {
  const item = await api("observations/" + encodeURIComponent(id));
  const body = openDetail("관측 상세"),
    img = el("img", null, "detail-image");
  img.src = item.image_url;
  img.alt = "대표 관측 이미지";
  body.append(
    img,
    facts([
      ["모델 예측", speciesName(item.predicted_species_id)],
      ["신뢰도", percent(item.confidence)],
      ["관측 시작", localTime(item.started_at)],
      ["마지막 탐지", localTime(item.ended_at)],
      ["탐지 프레임", item.frame_count],
      ["장비", item.device_id],
      ["Detector", roleLabel(item, "detector")],
      ["Classifier", roleLabel(item, "classifier")],
      ...Object.entries(item.inference_runtime || {}).flatMap(([role, runtime]) =>
        runtime.executor === "tensorrt"
          ? [[role + " 실행", "TensorRT · " + runtime.requested_precision.toUpperCase() + " 요청"],
             [role + " 엔진 SHA-256", runtime.engine_sha256]]
          : [[role + " 실행", runtime.executor === "pytorch"
                ? "PyTorch · " + runtime.device + " · " + runtime.precision.toUpperCase()
                : "ONNX Runtime · " + runtime.provider]],
      ),
      ["관측 ID", id],
      ["검수 상태", reviewNames[item.review_status]],
      ...(item.review
        ? [
            [
              "검수 종",
              item.review.species_id
                ? speciesName(item.review.species_id)
                : "—",
            ],
            ["검수 시각", localTime(item.review.reviewed_at)],
            ["메모", item.review.note || "—"],
          ]
        : []),
    ]),
    el("h3", "모델 예측 순위"),
  );
  const list = el("ol");
  for (const p of item.top_k_predictions)
    list.append(
      el(
        "li",
        (p.name || speciesName(p.species_id)) + " · " + percent(p.confidence),
      ),
    );
  const form = el("form", null, "form-stack"),
    status = el("select"),
    correction = el("input"),
    memo = el("input");
  const datalist = el("datalist");
  datalist.id = "taxonomy-options";
  for (const s of species) optionList(datalist, s.species_id, s.name);
  correction.setAttribute("list", datalist.id);
  correction.placeholder = "Taxonomy ID 선택 또는 입력";
  correction.value = item.review?.species_id || "";
  memo.value = item.review?.note || "";
  for (const key of ["approved", "corrected", "misclassified", "non_bird"])
    option(status, key, reviewNames[key]);
  status.value = item.review?.status || "approved";
  for (const [label, field] of [
    ["검수 결과", status],
    ["수정한 종 ID", correction],
    ["메모", memo],
  ]) {
    const wrap = el("label", label);
    wrap.append(field);
    form.append(wrap);
  }
  const toggle = () => {
    correction.parentElement.hidden = status.value !== "corrected";
    correction.required = !correction.parentElement.hidden;
  };
  status.onchange = toggle;
  toggle();
  const save = el("button", "검수 저장", "primary");
  form.append(datalist, save);
  form.onsubmit = guard(async (e) => {
    e.preventDefault();
    save.disabled = true;
    try {
      await api("observations/" + encodeURIComponent(id) + "/review", {
        method: "PATCH",
        body: {
          status: status.value,
          species_id:
            status.value === "corrected" ? correction.value.trim() : null,
          note: memo.value,
        },
      });
      await observation(id);
      note("detail-notice", "검수를 저장했습니다.");
      await refresh();
    } finally {
      save.disabled = false;
    }
  }, "detail-notice");
  body.append(list, form);
}
function optionList(container, value, name) {
  const o = el("option");
  o.value = value;
  o.label = name;
  container.append(o);
}
function dayRange() {
  const start = new Date();
  start.setHours(0, 0, 0, 0);
  const end = new Date(start);
  end.setDate(end.getDate() + 1);
  return [start, end];
}
function charts(stats, start, end) {
  const bars = el("div", null, "bars"),
    axis = el("div", null, "axis");
  const counts = new Map(
    stats.by_hour.map((x) => [Date.parse(x.hour), x.count]),
  );
  const peak = Math.max(1, ...counts.values());
  for (
    let time = Math.floor(start.getTime() / 3600000) * 3600000;
    time < end.getTime();
    time += 3600000
  ) {
    const n = counts.get(time) || 0,
      bar = el("span", null, "bar");
    const text =
      new Date(time).toLocaleTimeString("ko-KR", {
        hour: "2-digit",
        minute: "2-digit",
        hour12: false,
      }) +
      " · " +
      n +
      "건";
    bar.style.height = (n ? (100 * n) / peak : 0) + "%";
    bar.title = text;
    bar.setAttribute("aria-label", text);
    bars.append(bar);
  }
  axis.append(el("span", "00시"), el("span", "12시"), el("span", "24시"));
  $("hours").replaceChildren(bars, axis);
  const maxSpeciesCount = stats.by_species.reduce((max, s) => Math.max(max, s.count), 1);
  const rows = stats.by_species.map((s) => {
    const row = el("div", null, "species-row"),
      meter = el("div", null, "meter"),
      fill = el("i");
    fill.style.width = (100 * s.count) / maxSpeciesCount + "%";
    meter.append(fill);
    row.append(
      el("span", s.name || speciesName(s.species_id)),
      meter,
      el("b", s.count),
    );
    return row;
  });
  $("species-bars").replaceChildren(
    ...(rows.length ? rows : [empty("오늘의 관측이 없습니다.")]),
  );
}
function dateBound(s, tomorrow) {
  const d = new Date(s + "T00:00:00");
  if (tomorrow) d.setDate(d.getDate() + 1);
  return d.toISOString();
}
function browserQuery() {
  const values = new FormData($("filters")),
    q = new URLSearchParams({ offset, limit });
  for (const [key, value] of values)
    if (value) {
      if (key === "from" || key === "to")
        q.set(
          key === "from" ? "started_from" : "started_to",
          dateBound(value, key === "to"),
        );
      else q.set(key, value);
    }
  return q;
}
function row(copy, nodes) {
  const r = el("article", null, "list-row"),
    c = el("div", null, "row-copy");
  c.append(...copy);
  r.append(c, ...nodes);
  return r;
}
const settingLabels = {
  "capture.source": "카메라 입력", "capture.width": "너비 (px)", "capture.height": "높이 (px)",
  "capture.sample_fps": "초당 표집 프레임", "detector.confidence_threshold": "탐지 신뢰도",
  "classifier.confidence_threshold": "분류 신뢰도", "classifier.top_k": "분류 후보 수",
  "observation.min_duration_sec": "최소 방문 시간 (초)", "observation.lost_timeout_sec": "방문 종료 대기 (초)",
  "observation.iou_threshold": "상자 겹침 기준 (IoU)", "sync.retry_interval_sec": "전송 재시도 간격 (초)",
  "sync.timeout_sec": "전송 제한 시간 (초)", "sync.batch_size": "한 번에 전송할 건수",
};
function settingsButton(d) {
  const button = el("button", "설정");
  button.onclick = guard(() => deviceSettings(d));
  return button;
}
async function deviceSettings(d) {
  const path = "devices/" + encodeURIComponent(d.device_id) + "/settings";
  const initial = await api(path, {auth:true});
  const body = openDetail(d.device_id + " · 장비 설정");
  if (!initial.report) {
    body.append(empty("이 장비는 원격 설정을 아직 보고하지 않았습니다."));
    return;
  }
  const summary = el("p"), form = el("form"), table = el("table");
  form.className = "device-settings";
  const head = table.createTHead().insertRow();
  for (const title of ["항목", "현재 적용값", "요청값", "변경할 값"]) head.append(el("th",title));
  const rows = table.createTBody(), inputs = {}, actual = {}, requested = {};
  const names = {synthetic:"합성", csi:"CSI", v4l2:"USB (V4L2)", webcam:"웹캠"};
  for (const [key,label] of Object.entries(settingLabels)) {
    const row = rows.insertRow();
    row.insertCell().textContent = label;
    actual[key] = row.insertCell(); requested[key] = row.insertCell();
    const cell = row.insertCell(), value = (initial.values || initial.report.values)[key];
    if (key === "capture.source") {
      const kind = el("select"), index = el("input");
      kind.setAttribute("aria-label",label); index.setAttribute("aria-label","센서 또는 장치 번호");
      for (const source of initial.report.sources) option(kind,source,names[source] || source);
      kind.value = value.split(":")[0];
      index.type = "number"; index.min = 0; index.max = 999; index.value = value.split(":")[1] || 0;
      kind.onchange = () => { index.hidden = kind.value === "synthetic"; };
      kind.onchange(); cell.append(kind,index);
      inputs[key] = () => kind.value === "synthetic" ? kind.value : kind.value + ":" + index.value;
    } else {
      const input = el("input");
      input.setAttribute("aria-label",label); input.type = "number"; input.step = "any";
      input.value = value ?? ""; input.required = !key.endsWith("confidence_threshold");
      input.placeholder = "모델 기본값"; cell.append(input);
      inputs[key] = () => input.value === "" ? null : input.valueAsNumber;
    }
  }
  let revision = initial.revision;
  function update(state) {
    const r = state.report;
    const pending = state.revision > r.revision;
    const dev = devices.find(item => item.device_id === d.device_id) || d;
    summary.textContent = [pending ? "적용 대기" : r.status === "failed" ? "실패 · " + r.error : "적용됨",
      "최근 프레임 (장비 시계) " + localTime(r.last_frame && r.last_frame * 1000), "전송 대기 " + (dev.pending_count ?? "—") + "건"].join(" · ");
    for (const key of Object.keys(inputs)) {
      actual[key].textContent = r.values[key] ?? "모델 기본값";
      requested[key].textContent = state.values ? state.values[key] ?? "모델 기본값" : "—";
    }
  }
  const save = el("button","설정 저장","primary"); save.type = "submit";
  form.append(table,save); body.append(summary,form); update(initial);
  form.onsubmit = event => {
    event.preventDefault();
    guard(async () => {
      save.disabled = true;
      try {
        const values = Object.fromEntries(Object.entries(inputs).map(([key,read]) => [key,read()]));
        const state = await api(path,{method:"PUT",body:{revision,values}});
        revision = state.revision; update(state); note("detail-notice");
      } finally { save.disabled = false; }
    },"detail-notice")();
  };
  async function refreshSettings() {
    if (!summary.isConnected || !$("detail").open) return;
    try { update(await api(path,{headers:{Authorization:"Bearer " + token}})); }
    catch (err) { if (summary.isConnected) note("detail-notice",err.message); }
    if (summary.isConnected) setTimeout(refreshSettings,2000);
  }
  setTimeout(refreshSettings,2000);
}
function deviceList() {
  const units = {
    cpu_percent: ["CPU 사용률", "%"],
    gpu_percent: ["GPU 사용률", "%"],
    memory_percent: ["메모리 사용률", "%"],
    gpu_thermal_zone_celsius: ["GPU 열 구역 온도", " °C"],
  };
  const rows = devices.map((d) =>
    row(
      [
        el("h3", d.device_id),
        el("span", "최근 Heartbeat · " + localTime(d.last_heartbeat), "meta"),
        el(
          "span",
          "Detector " +
            roleLabel(d, "detector") +
            " · Classifier " +
            roleLabel(d, "classifier"),
          "meta",
        ),
        el(
          "span",
          "전송 대기 " +
            (d.pending_count ?? "미보고") +
            (d.pending_count == null ? "" : "건"),
          "meta",
        ),
        ...Object.entries(d.metrics || {}).map(([key, value]) => {
          const text = Object.hasOwn(units, key)
            ? units[key][0] + " · " + value + units[key][1]
            : key + " · " + value;
          return el("span", text, "meta");
        }),
      ],
      [chip(d.online ? "Online" : "Offline", !d.online), settingsButton(d)],
    ),
  );
  $("device-list").replaceChildren(
    ...(rows.length ? rows : [empty("Heartbeat를 보낸 장비가 없습니다.")]),
  );
}
async function modelDetail(key) {
  const m = await api("models/" + encodeURIComponent(key)),
    body = openDetail("모델 상세");
  body.append(
    el("h3", m.key),
    facts([
      ["역할", m.role],
      ["기본 백엔드", m.preferred_backend || m.backend],
      ...(m.artifacts ? [["모델 파일", Object.values(m.artifacts).map(a => a.path).join(", ")]] : []),
      ["아키텍처", m.architecture],
      ["생성", localTime(m.created_at)],
      ["학습 데이터셋", m.dataset_version || "기록 없음"],
      ["모델 파일", m.model_file],
      ["SHA-256", m.files?.[m.model_file] ?? "기록 없음"],
    ]),
    el("h3", "지원 클래스"),
  );
  const ul = el("ul");
  for (const s of m.labels || [])
    ul.append(el("li", s.index + " · " + s.name + " (" + s.species_id + ")"));
  body.append(
    ul,
    el("h3", "평가 지표"),
    el(
      "pre",
      Object.keys(m.evaluation || {}).length
        ? JSON.stringify(m.evaluation, null, 2)
        : "기록 없음",
    ),
  );
  const a = el("a", "Manifest 열기 ↗");
  a.href = "/api/v1/models/" + encodeURIComponent(key) + "/manifest";
  a.target = "_blank";
  a.rel = "noopener";
  body.append(a);
}
function modelList() {
  const rows = models.map((m) => {
    const b = el("button", "상세 보기");
    b.onclick = guard(() => modelDetail(m.key));
    return row(
      [
        el("span", m.role, "meta"),
        el("h3", m.key),
        el("span", (m.preferred_backend || m.backend) + " · " + m.architecture, "meta"),
      ],
      [b],
    );
  });
  $("model-list").replaceChildren(
    ...(rows.length ? rows : [empty("등록된 모델 패키지가 없습니다.")]),
  );
}
function deploymentState() {
  const d = devices.find(
    (x) => x.device_id === $("deploy").elements.device.value,
  );
  if (!d) {
    $("deploy-state").replaceChildren(
      empty("먼저 Edge에서 Heartbeat를 전송하세요."),
    );
    return;
  }
  const a = d.actual_state || {},
    want = d.desired_state || {};
  const firstDeployment = !a.detector && !a.classifier && !d.detector_id && !d.classifier_id;
  for (const role of ["detector", "classifier"]) {
    const select = $("deploy").elements[role];
    select.required = firstDeployment;
    if (select.options[0]?.value === "")
      select.options[0].textContent = firstDeployment ? "첫 배포 모델 선택" : "현재 모델 유지";
  }
  $("deploy-state").replaceChildren(
    chip(
      deployNames[d.deployment_status] || deployNames[a.status] || "미보고",
      ["failed", "rolled_back"].includes(d.deployment_status),
    ),
    facts([
      ["장비", d.device_id],
      ["목표 리비전", want.revision],
      ["보고 리비전", a.revision],
      ["목표 Detector", want.detector || (firstDeployment ? "선택 대기" : "현재 모델 유지")],
      ["목표 Classifier", want.classifier || (firstDeployment ? "선택 대기" : "현재 모델 유지")],
      ["활성 Detector", a.detector],
      ["활성 Classifier", a.classifier],
      ["마지막 오류", a.error || "없음"],
    ]),
  );
}
function deployControls() {
  const f = $("deploy").elements;
  choices(
    f.device,
    devices.map((d) => [d.device_id, d.device_id]),
  );
  for (const role of ["detector", "classifier"])
    choices(
      f[role],
      models.filter((m) => m.role === role).map((m) => [m.key, m.key]),
      "현재 모델 유지",
    );
  deploymentState();
}
async function refresh() {
  const myEpoch = ++epoch,
    page = route;
  if (page === "overview") {
    const [start, end] = dayRange(),
      q = new URLSearchParams({
        started_from: start.toISOString(),
        started_to: end.toISOString(),
      });
    const [stats, recent, labels] = await Promise.all([
      api("statistics?" + q),
      api("observations?limit=4"),
      api("species"),
    ]);
    if (myEpoch !== epoch) return;
    species = labels.items;
    $("today-count").textContent = stats.observations;
    $("species-count").textContent = stats.species;
    $("pending-count").textContent = stats.pending;
    charts(stats, start, end);
    cards("recent", recent.items);
  } else if (page === "observations") {
    const [items, labels] = await Promise.all([
      api("observations?" + browserQuery()),
      api("species"),
    ]);
    if (myEpoch !== epoch) return;
    species = labels.items;
    choices(
      $("filters").elements.species_id,
      species.map((s) => [s.species_id, s.name]),
      "전체 종",
    );
    cards("results", items.items);
    $("result-count").textContent = "관측 " + items.total + "건";
    $("prev").disabled = offset === 0;
    $("next").disabled = offset + limit >= items.total;
    $("page-number").textContent =
      (items.total ? Math.floor(offset / limit) + 1 : 0) +
      " / " +
      Math.ceil(items.total / limit);
  } else if (page === "devices" || page === "deployment") {
    const [d, m] = await Promise.all([
      api("devices"),
      page === "deployment" ? api("models") : null,
    ]);
    if (myEpoch !== epoch) return;
    devices = d.items;
    if (m) {
      models = m.items;
      deployControls();
    } else deviceList();
  } else {
    const res = await api("models");
    if (myEpoch !== epoch) return;
    models = res.items;
    modelList();
  }
  $("updated").textContent = new Date().toLocaleTimeString("ko-KR") + " 갱신";
}
function navigate() {
  route = Object.hasOwn(titles, location.hash.slice(1))
    ? location.hash.slice(1)
    : "overview";
  note("notice");
  $("title").textContent = titles[route];
  document.title = titles[route] + " · BirdCam";
  $("context").textContent = new Intl.DateTimeFormat("ko-KR", {
    dateStyle: "full",
  }).format(new Date());
  for (const s of document.querySelectorAll(".view")) s.hidden = s.id !== route;
  for (const a of document.querySelectorAll("nav a")) {
    if (a.hash === "#" + route) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  guard(refresh)();
}
$("open-token").onclick = credentials;
$("detail").querySelector(".close").onclick = () => $("detail").close();
$("filters").onsubmit = guard(async (e) => {
  e.preventDefault();
  offset = 0;
  await refresh();
});
$("prev").onclick = guard(async () => {
  offset = Math.max(0, offset - limit);
  await refresh();
});
$("next").onclick = guard(async () => {
  offset += limit;
  await refresh();
});
$("refresh").onclick = guard(async () => {
  note("notice");
  await refresh();
});
$("upload").onsubmit = guard(async (e) => {
  e.preventDefault();
  const form = e.currentTarget,
    button = form.querySelector("button");
  button.disabled = true;
  try {
    const m = await api("models", { method: "POST", body: new FormData(form) });
    form.reset();
    await refresh();
    note("notice", m.key + " 패키지를 등록했습니다.");
  } finally {
    button.disabled = false;
  }
});
$("deploy").elements.device.onchange = deploymentState;
$("deploy").onsubmit = guard(async (e) => {
  e.preventDefault();
  const form = e.currentTarget,
    f = form.elements,
    button = form.querySelector("button");
  if (!f.detector.value && !f.classifier.value)
    throw Error("배포할 모델을 하나 이상 선택하세요.");
  button.disabled = true;
  try {
    await api(
      "devices/" + encodeURIComponent(f.device.value) + "/desired-state",
      {
        method: "PUT",
        body: {
          detector: f.detector.value || null,
          classifier: f.classifier.value || null,
        },
      },
    );
    await refresh();
    note("notice", "배포를 요청했습니다.");
  } finally {
    button.disabled = false;
  }
});
window.addEventListener("hashchange", navigate);
setInterval(() => {
  if (["devices", "deployment"].includes(route) && !document.hidden)
    guard(refresh)();
}, 5000);
navigate();

const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const source = fs.readFileSync(require("node:path").join(__dirname, "../scripts/static_r28/r28_app.js"), "utf8");
const render = source.slice(source.indexOf("  function renderLiveGtResult("),
  source.indexOf("  async function evaluateLiveJobWithCocoGt("));
const elements = {};
function elem(text = "") {
  return {textContent: text, style: {}, children: [], appendChild(child) {this.children.push(child);}};
}
const context = {
  $: id => elements[id] ??= elem(), STATE: {},
  el: (tag, attrs, text) => elem(text), unwrapPostHocEval: value => value,
  fmtFiniteInt: String, fmtPct2: String, fmtSignedDiff: (p, n) => p - n,
  formatIdentityBasis: () => "fixture"
};
vm.createContext(context);
vm.runInContext(render, context);
const fromReceipt = {job_id:"synthetic",mode:"W",phase2_scope:{id:"06",labels:["resistor"],region:"left"}};
function check(result, title, state = {}) {
  for (const id of Object.keys(elements)) delete elements[id];
  context.STATE = state;
  context.renderLiveGtResult(result);
  assert.match(elements.liveGtStatus.textContent,title);
  return elements.liveGtResultBox.children.map(child => child.textContent).join("\n");
}
const base = {eval_scope:"full_image",whole_board_f1_valid:true,metrics:{tp:0,fp:15,fn:6,total_predictions:15,total_gt:6}};
const scope = fromReceipt.phase2_scope;
assert.equal(scope.id, "06");
const text = check({...base,whole_board_f1_valid:false,phase2_scope:{...scope,unauthorized_prediction_ids:Array(7).fill("fixture")}},
  /独立指令评分/, {activeResult:fromReceipt});
assert.match(text,/0\/15\/6/);
assert.match(text,/越权框 7/);
assert.doesNotMatch(text,/覆盖窗口/);
check({...base,eval_scope:"partial_windows",whole_board_f1_valid:false,phase2_scope:scope,eval_windows:[{window_id:"test"}]}, /局部窗口内的独立指令评分/);
check({...base,eval_scope:"partial_windows",whole_board_f1_valid:false,eval_windows:[{window_id:"test"}]}, /局部已核窗口评分/);
check({...base,whole_board_f1_valid:false}, /评分范围未知/);
assert.doesNotMatch(elements.liveGtResultBox.children.map(x=>x.textContent).join(" "), /F1=/);
check({...base, metrics:{tp:0,fp:0,fn:0,total_gt:0,total_predictions:0}}, /整图标注评分/);
const spatial = {...base, whole_board_f1_valid:false, spatial_scope:{
  region_cn:"左半边", target_class:"resistor", in_region_pred_count:1, cross_region_violation_count:2}};
assert.match(check(spatial, /空间指令严格评分/), /左半边.*resistor.*跨区框 2.*FP/);
assert.match(check({...spatial, eval_scope:"partial_windows", eval_windows:[{window_id:"w"}]},
  /局部窗口内的空间指令严格评分/), /覆盖窗口.*w/);
check(null,/未导入标注/, {activeResult:fromReceipt});
assert.equal(elements.predCountLabel.textContent, "预测数量，需复核");
const single = {...base, single_class_eval:{target_class:"resistor", pred_count:1, gt_count:1,
  tp:1, fp:0, fn:0, precision:1, recall:1, f1:1},
  metrics:{tp:1, fp:0, fn:1, total_predictions:1, total_gt:2, precision:1, recall:0.5, f1:2/3}};
const rendered = check(single, /目标单类/);
assert.match(rendered, /resistor.*1\/0\/0.*F1=1[\s\S]*六类参考.*1\/0\/1.*F1=0\.666/);
assert.match(check({...single, eval_scope:"partial_windows", whole_board_f1_valid:false},
  /局部.*目标单类/), /局部.*六类参考/);
assert.doesNotMatch(check({...spatial,single_class_eval:single.single_class_eval},
  /空间指令严格评分/), /六类参考/);
assert.doesNotMatch(check({...single,phase2_scope:scope}, /独立指令评分/), /六类参考/);
assert.doesNotMatch(check({...single,whole_board_f1_valid:false}, /评分范围未知/), /F1=/);
const historical = {activeResult:{scope_warning:"仅核对左半图 resistor",instruction_spec:{raw_instruction:"左半边的电阻和散热片"}}};
check(null, /仅核对左半图 resistor/, historical);
assert.match(elements.liveGtStatus.textContent, /电阻和散热片/);
assert.equal(elements.liveGtDrawer.open, true);
const warningText = check(spatial, /空间指令严格评分/, historical);
assert.match(warningText, /电阻和散热片.*仅核对左半图 resistor/);
assert.doesNotMatch(check(single, /目标单类/), /仅核对左半图 resistor/);
console.log(JSON.stringify({passed:16, fixture:fromReceipt.job_id, kind:"DOM unit replay"}));

// A mapping is scoped to a specific upload, COCO file and selected image.
context.resetGtMapping();
assert.equal(context.gtMappingOptions().target_image_id, null);
elements.liveGtImageId.value = "2";
elements.liveGtConfirm.checked = true;
assert.equal(context.gtMappingOptions().target_image_id, 2);
assert.equal(context.gtMappingOptions().confirm_manual_mapping, true);
elements.liveGtImageId.value = "1.5";
assert.throws(() => context.gtMappingOptions());
context.resetGtMapping();
assert.equal(context.gtMappingOptions().confirm_manual_mapping, false);

// Hold the simulated POST open and replay reset/reload of the same job ID.
async function checkPendingMapping() {
  const { $ } = context;
  const state = context.STATE = {activeJobId: "same", activeResult: {}, liveGtSeq: 0, evaluatingLiveGt: false, pendingQueries: new Set()};
  context.document = {querySelectorAll: () => []};
  const requests = [];
  context.apiJson = (url, options) => new Promise((resolve, reject) => {
    requests.push({url, body: JSON.parse(options.body), resolve, reject});
  });
  context.renderClassCounts = () => {};
  $("liveSvg").dataset = {};
  vm.runInContext(source.slice(source.indexOf("  function clearStaleResults("),
      source.indexOf("  function setMethod(")) +
    source.slice(source.indexOf("  async function evaluateLiveJobWithCocoGt("),
      source.indexOf("  function applyCompletedResult(")) +
    source.slice(source.indexOf('    if ($("fileLiveGtCoco")) {'),
      source.indexOf('    $("selCmpResultView").onchange')), context);

  function controls(pending, canEvaluate = true) {
    for (const id of ["liveGtImageId", "liveGtConfirm", "fileLiveGtCoco"]) {
      assert.equal($(id).disabled, pending, id);
    }
    assert.equal($("btnEvalLiveGt").disabled, pending || !canEvaluate);
  }
  async function start(id) {
    $("fileLiveGtCoco").files = [{text: async () => "{}"}];
    $("fileLiveGtCoco").onchange();
    controls(false);
    $("liveGtImageId").value = String(id);
    $("liveGtImageId").oninput();
    $("liveGtConfirm").checked = true;
    const done = $("btnEvalLiveGt").onclick();
    controls(true);
    await new Promise(resolve => setImmediate(resolve));
    const request = requests.at(-1);
    assert.equal(request.url, "/api/jobs/same/evaluate_gt");
    assert.equal(request.body.target_image_id, id);
    assert.equal(request.body.confirm_manual_mapping, true);
    controls(true);
    return {...request, done};
  }

  const first = await start(2);
  $("liveGtImageId").oninput();
  $("fileLiveGtCoco").onchange();
  const duplicate = $("btnEvalLiveGt").onclick();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(requests.length, 1);
  await duplicate;
  assert.equal($("liveGtConfirm").checked, true);
  first.resolve({post_hoc_eval: {...base, coco_image_id: 2}});
  await first.done;
  controls(false);
  assert.equal(state.liveMapping.target_image_id, 2);
  assert.equal($("liveGtConfirm").checked, false);

  const failed = await start(3);
  failed.reject(new Error("failed POST"));
  await failed.done;
  controls(false);
  assert.match($("liveGtStatus").textContent, /failed POST/);
  assert.equal(state.liveMapping.target_image_id, 2);

  const stale = await start(4);
  context.clearStaleResults();
  controls(false, false);
  state.activeJobId = "same";
  state.activeResult = {};
  const current = await start(5);
  stale.resolve({post_hoc_eval: {...base, coco_image_id: 4}});
  await stale.done;
  controls(true);
  assert.equal(state.liveMapping, null);
  current.resolve({post_hoc_eval: {...base, coco_image_id: 5}});
  await current.done;
  controls(false);
  assert.equal(state.liveMapping.target_image_id, 5);
  $("fileLiveGtCoco").files = [];
  $("fileLiveGtCoco").onchange();
  controls(false, false);
  console.log("GT input lock, retry and same-job reload passed");
}
checkPendingMapping().catch(error => { console.error(error); process.exitCode = 1; });

async function checkQueryExports() {
  const controls = {};
  const $ = id => controls[id] ??= elem();
  const state = {activeJobId: "A", activeResult: {mode: "COMPOSITE_YOLO", predictions: [{}, {}]}, pendingQueries: new Set()};
  const quick = {getAttribute: () => "只要电容"};
  const ctx = {
    STATE: state, $, window: {location: {}}, renderClassCounts() {}, renderOverlay() {},
    document: {querySelectorAll: () => [quick]},
    async apiJson(url, options) {
      const text = JSON.parse(options.body).query_text;
      if (text !== "只要电容") throw Error("不支持该范围");
      return {job_id: "A", query_id: "cap", predicted_count: 1, query_spec: {raw_query: text}};
    }
  };
  vm.createContext(ctx);
  vm.runInContext(source.slice(source.indexOf("  async function scoreActiveQuery("),
    source.indexOf("  // ===== Compare Tab")) +
    source.slice(source.indexOf("  function syncLiveGtControls("), source.indexOf("  function resetGtMapping(")) +
    source.slice(source.indexOf('    $("btnRunCompositeQuery").onclick'), source.indexOf('    document.querySelectorAll(".btn-inst-quick")')) +
    source.slice(source.indexOf('    $("btnExportJson").onclick'), source.indexOf("    // Compare controls")), ctx);
  const submit = text => ctx.runCompositeQuery($("inpCompositeQuery").value = text);
  for (const invalid of ["找电阻和LED", "  "]) {
    await submit("只要电容");
    for (const id of ["btnExportJson", "btnExportPng"]) {
      assert.equal($(id).disabled, false);
      $(id).onclick();
      assert.match(ctx.window.location.href, /\/A\/cap$/);
    }
    await submit(invalid);
    assert.equal($("queryScopeScore").hidden, true);
    assert.match($("predCountLabel").textContent, /上次/);
    assert.match($("queryFeedbackBox").textContent, /只要电容/);
    for (const id of ["btnExportJson", "btnExportPng"]) {
      assert.equal($(id).disabled, true);
      ctx.window.location.href = "";
      $(id).onclick();
      assert.equal(ctx.window.location.href, "");
    }
  }
  state.liveCoco = {};
  await submit("只要电容");
  assert.match($("queryFeedbackBox").textContent, /评分失败/);
  assert.equal($("btnExportJson").disabled, false);
  console.log("Rejected queries cannot export a previous result");

  let finish;
  const requests = [];
  ctx.apiJson = async (url, options) => {
    const data = JSON.parse(options.body);
    requests.push(data);
    if (url.endsWith("evaluate_gt")) return new Promise(resolve => { finish = resolve; });
    return {job_id: "A", query_id: "res", predicted_count: 1, query_spec: {raw_query: data.query_text}};
  };
  const pending = submit("找左半边的电阻");
  await new Promise(resolve => setImmediate(resolve));
  for (const c of [quick, $("inpCompositeQuery"), $("btnRunCompositeQuery"), $("btnExportJson"), $("btnExportPng")]) {
    assert.equal(c.disabled, true);
  }
  await quick.onclick(); // Also guard a click queued before the button was disabled.
  assert.equal(requests.length, 2);
  assert.equal($("inpCompositeQuery").value, "找左半边的电阻");
  assert.equal($("queryFeedbackBox").style.display, "block");
  finish({...state.activeQuery, post_hoc_query_eval: {pred_count: 1, gt_count: 1, f1_display: "1"}});
  await pending;
  assert.equal(quick.disabled, false);
  assert.equal($("inpCompositeQuery").disabled, false);
  assert.equal($("queryScopeScore").hidden, false);
  $("btnExportJson").onclick();
  assert.match(ctx.window.location.href, /\/A\/res$/);
  $("inpCompositeQuery").value = "只找电容";
  $("inpCompositeQuery").oninput();
  assert.equal($("queryScopeScore").hidden, true);
  assert.equal($("btnExportJson").disabled, true);

  state.activeQuery = null;
  $("totalPredCount").textContent = "2";
  ctx.renderQuery({scope_warning: "重新查询", query_spec: {raw_query: "电容左边的电阻"}, predicted_count: 1});
  assert.equal(state.activeQuery, null);
  assert.equal($("totalPredCount").textContent, "2");
  assert.match($("queryFeedbackBox").textContent, /重新查询/);
  assert.equal($("btnExportJson").disabled, true);
  assert.equal($("btnExportPng").disabled, true);
  console.log("Query controls stay consistent during scoring and stale history replay");
}
checkQueryExports().catch(error => { console.error(error); process.exitCode = 1; });

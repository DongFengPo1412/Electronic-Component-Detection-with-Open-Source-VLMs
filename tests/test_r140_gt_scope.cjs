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
check(null,/未导入标注/, {activeResult:fromReceipt});
assert.equal(elements.predCountLabel.textContent, "预测数量，需复核");
console.log(JSON.stringify({passed:6, fixture:fromReceipt.job_id, kind:"DOM unit replay"}));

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

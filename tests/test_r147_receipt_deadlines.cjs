const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const path = require("node:path");
const src = fs.readFileSync(path.join(__dirname, "../scripts/static_r28/r28_app.js"), "utf8");
const extract = name => src.slice(src.indexOf("  async function " + name + "(")).split("\n  }")[0] + "\n  }";
const token = "00112233-4455-6677-8899-aabbccddeeff";
const checks = [];
const watchdog = setTimeout(() => { console.error("Scenario did not settle"); process.exit(1); }, 10000);
async function main() {
  for (const [url, method, ms] of [["/api/upload", "POST", 120000], ["/api/jobs", "POST", 30000], ["/api/jobs/ex", "GET", 15000]]) {
    for (const body of [false, true]) {
      let entered;
      const ready = new Promise(resolve => { entered = resolve; });
      let expire;
      const ctx = {
        AbortController,
        setTimeout(callback, delay) { assert.equal(delay, ms); expire = callback; return 1; },
        clearTimeout() {},
        fetch(_url, { signal }) {
          const hang = () => new Promise((_, reject) => {
            const abort = () => reject(new Error("aborted"));
            if (signal.aborted) abort();
            else signal.addEventListener("abort", abort, { once: true });
            entered();
          });
          return body ? Promise.resolve({ ok: true, text: hang }) : hang();
        }
      };
      vm.runInNewContext(extract("apiJson"), ctx);
      const failure = assert.rejects(ctx.apiJson(url, { method }), /请求等待超时/);
      await ready;
      expire();
      await failure;
      checks.push(url + (body ? ":body" : ":headers"));
    }
  }
  for (const [endpoint, key, variant] of [
    ["/api/jobs", "job_id", "immediate"],
    ["/api/comparisons", "comparison_id", "delayed"],
    ["/api/jobs", "job_id", "wrong-token"],
    ["/api/comparisons", "comparison_id", "wrong-upload"]
  ]) {
    let post = 0;
    let get = 0;
    const ctx = {
      crypto: { randomUUID: () => token },
      setTimeout: callback => queueMicrotask(callback),
      async apiJson(url, options) {
        if (options.method === "POST") {
          assert.equal(url, endpoint);
          assert.equal(options.headers["X-Submission-ID"], token);
          post++;
          throw new Error("response lost");
        }
        assert.equal(url, "/api/submission_receipts/" + token);
        get++;
        if (variant === "delayed" && get === 1) throw new Error("not registered");
        return {
          request_id: variant === "wrong-token" ? "wrong" : token,
          upload_id: variant === "wrong-upload" ? "other" : "our-upload",
          [key]: "result"
        };
      }
    };
    vm.runInNewContext(extract("submitWithReceipt"), ctx);
    const run = ctx.submitWithReceipt(endpoint, { upload_id: "our-upload" }, key);
    if (variant.startsWith("wrong")) await assert.rejects(run, { submissionId: token });
    else assert.equal((await run)[key], "result");
    assert.equal(post, 1);
    assert.equal(get, variant === "immediate" ? 1 : variant === "delayed" ? 2 : 3);
    checks.push(variant);
  }
  assert.equal(checks.length, 10);
  console.log(JSON.stringify({ completed: true, checks }));
}
main().catch(error => { console.error(error); process.exitCode = 1; }).finally(() => clearTimeout(watchdog));

import test from "node:test";
import assert from "node:assert/strict";
import {retrieve,tokens,CORPUS} from "../demo/retrieval.mjs";
test("keyword ranking finds BM25 passage",()=>assert.equal(retrieve("How does BM25 rank passages?")[0].id,"P03"));
test("held-out topic queries retrieve expected evidence",()=>{
 for(const [q,id] of [["OpenTelemetry tracing","P07"],["tenant filters leakage","P08"],["grounded citations abstain","P05"],["numeric vector embedding","P02"],["recall precision evaluation","P06"]]) assert.equal(retrieve(q)[0].id,id,q);
});
test("no matching evidence",()=>{assert.deepEqual(retrieve("xylophone penguin"),[]);assert.deepEqual(retrieve("what is the?"),[]);});
test("bounds and types",()=>{for(const v of [0,6,1.5,NaN])assert.throws(()=>retrieve("BM25",v),RangeError);assert.throws(()=>retrieve("x".repeat(501)),RangeError);assert.throws(()=>retrieve(null),RangeError);});
test("score ordering deterministic and bounded",()=>{const a=retrieve("retrieval search",2);assert.equal(a.length,2);assert.ok(a[0].score>=a[1].score);assert.deepEqual(a,retrieve("retrieval search",2));});
test("normalizes and returns real corpus passages",()=>{assert.deepEqual(tokens("BM25, THE ＢＭ２５"),["bm25","bm25"]);const r=retrieve("BM25");assert.ok(r.every(d=>CORPUS.some(c=>c.id===d.id&&c.text===d.text)&&d.matched.length>0));});

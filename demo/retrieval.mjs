// Educational, local-only BM25 retrieval. Scores rank documents; they are not probabilities.
const STOP = new Set("a an the and or is are was were to of in on for with how what when why where which can could does do did i we you it this that my me".split(" "));
export const CORPUS = Object.freeze([
  {id:"P01",title:"Chunking",text:"Chunking divides long documents into smaller passages. Overlap preserves context at passage boundaries while increasing index size."},
  {id:"P02",title:"Embeddings",text:"An embedding maps text into a numeric vector. Semantic retrieval compares vectors for similarity and can find related wording."},
  {id:"P03",title:"Keyword retrieval",text:"BM25 ranks passages using term frequency, inverse document frequency and document length normalization. Keyword search works well for exact terminology."},
  {id:"P04",title:"Hybrid retrieval",text:"Hybrid retrieval combines keyword search and vector similarity. A ranking fusion method can merge candidate lists before reranking."},
  {id:"P05",title:"Grounding and citations",text:"A grounded answer uses retrieved evidence and cites passage identifiers. When sources do not support a claim, the system should abstain rather than invent details."},
  {id:"P06",title:"Evaluation",text:"Retrieval evaluation measures recall at k, precision and ranking quality on held-out queries. Answer evaluations check faithfulness against the retrieved evidence."},
  {id:"P07",title:"Observability",text:"Distributed tracing records retrieval, reranking and model latency. OpenTelemetry spans help investigate errors and slow requests without logging sensitive document content."},
  {id:"P08",title:"Document permissions",text:"Authorization must be enforced before retrieval. Tenant filters restrict document access and prevent cross-tenant leakage."},
].map(Object.freeze));
export function tokens(text) {
  if(typeof text !== "string") throw new TypeError("Expected text");
  return (text.normalize("NFKC").toLowerCase().match(/[\p{L}\p{N}]+/gu) || []).filter(t=>!STOP.has(t));
}
export function retrieve(query, topK=3) {
  if(typeof query !== "string" || query.length > 500) throw new RangeError("Use a query of at most 500 characters");
  if(!Number.isInteger(topK) || topK < 1 || topK > 5) throw new RangeError("topK must be 1–5");
  const terms = [...new Set(tokens(query))];
  if(!terms.length) return [];
  const docs = CORPUS.map(doc=>({doc,terms:tokens(doc.title+" "+doc.text)}));
  const average = docs.reduce((n,d)=>n+d.terms.length,0)/docs.length;
  const k1=1.5,b=0.75;
  return docs.map(({doc,terms:dt})=>{
    let score=0; const matched=[];
    for(const term of terms){
      const f=dt.filter(x=>x===term).length;
      if(!f) continue;
      const df=docs.filter(d=>d.terms.includes(term)).length;
      const idf=Math.log(1+(docs.length-df+0.5)/(df+0.5));
      score+=idf*f*(k1+1)/(f+k1*(1-b+b*dt.length/average));
      matched.push(term);
    }
    return {...doc,score,matched};
  }).filter(d=>d.score>0).sort((a,b)=>b.score-a.score||a.id.localeCompare(b.id)).slice(0,topK);
}

import { CORPUS, retrieve } from "./retrieval.mjs";
const form=document.querySelector("#search"), query=document.querySelector("#query"), k=document.querySelector("#k"), results=document.querySelector("#results"), status=document.querySelector("#status");
function item(parent, title, body, meta=""){
  const li=document.createElement("li"), strong=document.createElement("strong"), p=document.createElement("p");
  strong.textContent=title; p.textContent=body; li.append(strong,p);
  if(meta){const small=document.createElement("small");small.textContent=meta;li.append(small);}
  parent.append(li);
}
function search(){
  results.replaceChildren();
  try{
    const items=retrieve(query.value,Number(k.value));
    status.textContent=items.length? items.length+" matching passage(s). Review relevance before use.":"No matching terms in the corpus. Not enough evidence.";
    for(const d of items) item(results,d.id+" · "+d.title,d.text,"BM25 "+d.score.toFixed(3)+" · Matched: "+d.matched.join(", "));
  }catch(error){status.textContent=error.message;}
}
form.addEventListener("submit",e=>{e.preventDefault();search();});
for(const button of document.querySelectorAll("[data-query]")) button.addEventListener("click",()=>{query.value=button.dataset.query;search();query.focus();});
for(const d of CORPUS) item(document.querySelector("#corpus"),d.id+" · "+d.title,d.text);
search();

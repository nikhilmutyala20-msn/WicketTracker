const API="/api";const token=localStorage.getItem("wt_token");const authHeaders=()=>({"Authorization":`Bearer ${token}`});
async function api(path,options={}){const res=await fetch(API+path,{...options,headers:{...authHeaders(),...(options.headers||{})}});const data=await res.json().catch(()=>({detail:"Server response error"}));if(res.status===401){localStorage.removeItem("wt_token");location.href="/login.html";throw new Error("Please sign in again.")}if(!res.ok)throw new Error(data.detail||"Request failed");return data;}
function requireAuth(){if(!token)location.href="/login.html";}function logout(){localStorage.removeItem("wt_token");location.href="/";}document.querySelector("#logout")?.addEventListener("click",logout);
function escapeHtml(s){return String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;"}[c]));}
async function loadDashboard(){
  requireAuth();
  try{
    const [me,matches,jobs]=await Promise.all([api("/auth/me"),api("/matches"),api("/videos/jobs").catch(()=>[])]);
    document.querySelector("#welcome").textContent=`Welcome, ${me.name}`;
    document.querySelector("#totalMatches").textContent=matches.length;
    const jobsStat=document.querySelector("#totalJobs");
    if(jobsStat)jobsStat.textContent=jobs.length;
    const jobsEl=document.querySelector("#analyzedJobs");
    if(jobsEl){
      jobsEl.innerHTML=jobs.length?`<div class="table-wrap"><table><thead><tr><th>Video</th><th>Status</th><th>Line / Length</th><th>Tracked Points</th><th>Outputs</th></tr></thead><tbody>${jobs.slice(0,8).map(j=>{
        const d=j.delivery||{};
        const zone=(d.line_zone&&d.length_zone)?`${escapeHtml(d.line_zone)} / ${escapeHtml(d.length_zone)}`:(d.reason?escapeHtml(d.reason):"—");
        const links=[];
        if(j.overlay_url)links.push(`<a class="text-link" href="${j.overlay_url}" target="_blank">Overlay MP4</a>`);
        if(j.charts?.density)links.push(`<a class="text-link" href="${j.charts.density}" target="_blank">Heatmap</a>`);
        if(j.charts?.zone_matrix)links.push(`<a class="text-link" href="${j.charts.zone_matrix}" target="_blank">6x5 Matrix</a>`);
        return `<tr><td>${escapeHtml(j.filename)}</td><td><span class="status">${escapeHtml(j.analysis_status)}</span></td><td>${zone}</td><td>${d.point_count??0}</td><td>${links.join(" · ")||"—"}</td></tr>`;
      }).join("")}</tbody></table></div>`:`<p class="empty">No videos analyzed yet. <a class="text-link" href="/upload.html">Upload your first delivery clip →</a></p>`;
    }
    const el=document.querySelector("#recentMatches");
    el.innerHTML=matches.length?`<div class="table-wrap"><table><thead><tr><th>Match</th><th>Overs</th><th>Status</th><th>Created</th></tr></thead><tbody>${matches.slice(0,5).map(m=>`<tr><td>${escapeHtml(m.team_a)} vs ${escapeHtml(m.team_b)}</td><td>${m.overs}</td><td><span class="status">${m.status}</span></td><td>${new Date(m.created_at).toLocaleDateString()}</td></tr>`).join("")}</tbody></table></div>`:`<p class="empty">No matches yet. Create your first match.</p>`;
  }catch(e){console.error(e);}
}
async function loadMatches(){requireAuth();const el=document.querySelector("#matchList");try{const matches=await api("/matches");el.innerHTML=matches.length?`<div class="table-wrap"><table><thead><tr><th>Match</th><th>Overs</th><th>Status</th><th>Created</th></tr></thead><tbody>${matches.map(m=>`<tr><td>${escapeHtml(m.team_a)} vs ${escapeHtml(m.team_b)}</td><td>${m.overs}</td><td><span class="status">${m.status}</span></td><td>${new Date(m.created_at).toLocaleDateString()}</td></tr>`).join("")}</tbody></table></div>`:`<p class="empty">No matches created yet.</p>`;}catch(e){el.textContent=e.message;}}
document.querySelector("#matchForm")?.addEventListener("submit",async e=>{e.preventDefault();requireAuth();const msg=document.querySelector("#message");try{await api("/matches",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({team_a:document.querySelector("#teamA").value,team_b:document.querySelector("#teamB").value,overs:Number(document.querySelector("#overs").value)})});msg.textContent="Match created successfully.";e.target.reset();loadMatches();}catch(err){msg.textContent=err.message;}});
function renderAnalysisResult(result){
  const box=document.querySelector("#analysisResult");
  if(!box)return;
  const d=result.delivery||{};
  const pitchPt=d.pitching_point?`(${Number(d.pitching_point.x_meters).toFixed(2)}m, ${Number(d.pitching_point.y_meters).toFixed(2)}m)`:"Not confirmed";
  const chartEntries=[["Pitching Density Heatmap",result.charts?.density],["6x5 Line & Length Zone Matrix",result.charts?.zone_matrix],["3D Pitch Trajectory Map",result.charts?.pitch_3d]].filter(([,url])=>Boolean(url));
  box.innerHTML=`<div class="notice" style="margin-top:1.25rem;"><h3 style="margin-top:0;">Analysis Complete: ${escapeHtml(result.filename)}</h3><p><strong>Status:</strong> ${escapeHtml(result.analysis_status)} ${d.reason?`(${escapeHtml(d.reason)})`:""}</p><p><strong>Tracked Ball Points:</strong> ${d.point_count??0} · <strong>Pitching Point:</strong> ${pitchPt}</p><p><strong>Line Zone:</strong> ${escapeHtml(d.line_zone||"—")} · <strong>Length Zone:</strong> ${escapeHtml(d.length_zone||"—")}</p>${result.error?`<p class="error">${escapeHtml(result.error)}</p>`:""}</div>${result.overlay_url?`<div style="margin-top:1.25rem;"><h3>Trajectory Overlay Video</h3><video src="${result.overlay_url}" controls autoplay loop muted style="width:100%;max-height:480px;border-radius:12px;background:#000;"></video></div>`:""}${chartEntries.length?`<div style="margin-top:1.25rem;"><h3>Pitching &amp; Zone Analytics</h3><div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:1rem;">${chartEntries.map(([title,url])=>`<div style="background:rgba(255,255,255,0.04);padding:0.75rem;border-radius:12px;"><p style="margin:0 0 0.5rem 0;font-weight:600;">${title}</p><a href="${url}" target="_blank"><img src="${url}" alt="${title}" style="width:100%;border-radius:8px;"></a></div>`).join("")}</div></div>`:""}`;
}
document.querySelector("#uploadForm")?.addEventListener("submit",async e=>{
  e.preventDefault();
  requireAuth();
  const file=document.querySelector("#video").files[0];
  const msg=document.querySelector("#message");
  const btn=document.querySelector("#uploadBtn");
  const box=document.querySelector("#analysisResult");
  if(!file)return;
  const allowed=["video/mp4","video/quicktime","video/x-matroska"];
  if(!allowed.includes(file.type)){msg.textContent="Please choose an MP4, MOV or MKV video.";return;}
  if(file.size>500*1024*1024){msg.textContent="File exceeds 500 MB.";return;}
  const form=new FormData();
  form.append("file",file);
  if(btn)btn.disabled=true;
  if(box)box.innerHTML="";
  msg.textContent="Uploading & running YOLOv8 trajectory + heatmap pipeline (takes ~1–2 minutes)…";
  try{
    const result=await api("/videos/upload",{method:"POST",headers:{},body:form});
    msg.textContent="";
    renderAnalysisResult(result);
  }catch(err){
    msg.textContent=err.message;
  }finally{
    if(btn)btn.disabled=false;
  }
});
if(document.querySelector("#welcome"))loadDashboard();
if(document.querySelector("#matchList"))loadMatches();
if(document.querySelector("#uploadForm"))requireAuth();

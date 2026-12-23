'use strict';
(() => {
  const $ = selector => document.querySelector(selector)
  const $$ = selector => [...document.querySelectorAll(selector)]
  const { samples, hero, score, oil, scale, depth } = window.NUTRISCAN
  // A previous showcase used visible scale readings for the same sample IDs.
  samples.forEach(s => {
    if (s.photo.startsWith('assets/')) s.photo += '?v=val-1219'
  })
  const names = ['热量', '重量', '蛋白质', '碳水', '脂肪']
  const labels = { cafe1:'第一食堂', cafe2:'第二食堂', dfood:'中餐' }
  const methods = {
    resnet:'ResNet-50 · 联合训练',
    zero:'Qwen 9B · 零样本', joint:'Qwen D · 直接预测', lookup:'Qwen D · 估重查表'
  }
  const units = index => index === 0 ? 'kcal' : 'g'
  const fmt = (n, precision = 2) => Number(n).toFixed(precision)
  const select = (buttons, item) => buttons.forEach(btn => btn.setAttribute('aria-pressed', btn === item))
  function controls(key, update) {
    const buttons = $$('[data-' + key + ']')
    const activate = item => { select(buttons, item); update(item.dataset[key]) }
    buttons.forEach(btn => btn.addEventListener('click', () => activate(btn)))
    activate(buttons.find(btn => btn.getAttribute('aria-pressed') === 'true') || buttons[0])
  }
  // Header and dialogs
  const menu = $('.nav-toggle')
  function toggleNav(open) {
    $('#site-nav').classList.toggle('open',open)
    menu.setAttribute('aria-expanded',open)
    menu.setAttribute('aria-label',open ? '收起导航' : '打开导航')
    menu.querySelector('use').setAttribute('href',open ? '#x' : '#menu')
  }
  menu.addEventListener('click',() => toggleNav(menu.getAttribute('aria-expanded') !== 'true'))
  document.addEventListener('click',event => {if(!menu.contains(event.target)) toggleNav(false)})
  document.addEventListener('keydown',event => {
    if(event.key==='Escape' && menu.getAttribute('aria-expanded')==='true'){toggleNav(false);menu.focus()}
  })
  $$('dialog').forEach(dialog => {
    dialog.querySelector('[data-close]').addEventListener('click', () => dialog.close())
    dialog.addEventListener('click', e => {
      if(e.target!==dialog) return
      const r=dialog.getBoundingClientRect()
      if(e.clientX<r.left || e.clientX>r.right || e.clientY<r.top || e.clientY>r.bottom) dialog.close()
    })
  })
  const film = $('#film'), filmState=$('#film-state')
  const filmTitle=filmState.textContent, filmURL=film.querySelector('source').src
  let useBlob=false, localMovie
  // Native range streaming on supporting hosts and direct playback on file://.
  // A simple static server may ignore Range. In this case a Blob restores seeking.
  if(/^https?:/.test(filmURL)){
    fetch(filmURL,{method:'HEAD'}).then(res=>{
      useBlob=res.ok && !/bytes/i.test(res.headers.get('accept-ranges')||'')
    }).catch(()=>{})
  }
  async function fetchMovie(){
    const r=await fetch(filmURL,{headers:{Range:'bytes=0-1'}})
    if(r.status===206) {useBlob=false;return null}
    if(!r.ok) throw Error('video unavailable')
    return URL.createObjectURL(await r.blob())
  }
  const cinema=$('#cinema')
  async function openFilm(){
    if(cinema.open)return
    cinema.showModal()
    film.preload='metadata'
    if(useBlob && !film.hasAttribute('src')){
      filmState.textContent='正在加载短片…'
      try {
        localMovie ||= fetchMovie()
        const file=await localMovie
        if(file && !film.hasAttribute('src'))film.src=file
      } catch {
        useBlob=false
      }
    }
    if(!$('#cinema').open)return
    filmState.textContent=filmTitle
    if(film.ended) film.currentTime=0
    // Direct links may require a tap to start sound on mobile.
    film.play().catch(err => {
      if(err.name==='NotAllowedError')filmState.textContent='验证集选轮篇 · 点击播放键观看'
    })
  }
  $$('[data-play]').forEach(btn=>btn.addEventListener('click',openFilm))
  function filmLink(){
    if(location.hash==='#film') openFilm()
    else if(cinema.open) cinema.close()
  }
  window.addEventListener('hashchange',filmLink)
  filmLink()
  film.addEventListener('playing',()=>{filmState.textContent=filmTitle})
  film.addEventListener('error',()=>{filmState.textContent='播放失败，可下载 MP4 观看。'})
  cinema.addEventListener('close', () => {
    film.pause()
    if(location.hash==='#film')history.replaceState(null,'',location.pathname+location.search)
  })
  $('#hero-fields').innerHTML=hero.map((n,i)=>'<div><span>'+names[i]+'</span><strong>'+fmt(n,1)+' '+units(i)+'</strong></div>').join('')
  $('#show-hero').addEventListener('click',()=>$('#hero-dialog').showModal())
  // Saved meal-level predictions and the item-by-item lookup breakdown.
  const picture=$('#sample-picture'), model=$('#model')
  const dots=['#67a278','#ef8b56','#d4af45','#7a9cc5']
  let current=0, previous='joint'
  let exportMeal
  const exportMessage=$('#export-message')
  bindMealExports($('.meal-exports'),()=>exportMeal,message=>{
    exportMessage.textContent=message
    exportMessage.hidden=false
  })
  function renderParts(foods) {
    const show=model.value==='lookup'
    $('#parts').hidden=!show
    $('#lookup-shortcut').setAttribute('aria-expanded', String(show))
    $('#lookup-shortcut span').textContent=show?'返回整餐预测':'查看食物克数与热量'
    if(!show) return
    $('#food-parts').replaceChildren(...foods.map(item=>{
      const chip=document.createElement('div')
      const values=document.createElement('span')
      chip.textContent=item.name
      values.textContent=fmt(item.mass,1)+' g · '+fmt(item.calories,1)+' kcal'
      chip.append(values)
      return chip
    }))
  }
  function renderMeal(){
    const s=samples[current], y=s.pred[model.value], t=s.truth
    const diff=y[0]-t[0]
    if(model.value!=='lookup') previous=model.value
    if(picture.getAttribute('src')!==s.photo) picture.setAttribute('src',s.photo)
    picture.alt=s.title+'，来自'+labels[s.domain]+'的测试图'
    $('#sample-name').textContent=s.title
    $('#source-tag').textContent=s.domain==='dfood'?'DFood-TJ · 已遮挡秤屏':'Nutrition5k · '+labels[s.domain]
    exportMessage.hidden=true
    exportMeal={
      title:s.title, stamp:$('#source-tag').textContent, photo:picture, logo:$('.brand img'),
      data:{
        model:model.selectedOptions[0].textContent, model_id:model.value,
        calories:y[0], mass:y[1], protein:y[2], carbs:y[3], fat:y[4],
        dishes:model.value==='lookup'?s.parts.slice().sort((a,b)=>b.kcal-a.kcal)
          .map(item=>({name:item.name, mass:item.mass, calories:item.kcal})):[]
      }
    }
    $('#main-photo').title=s.id
    $('#energy').innerHTML=
      '<div><small>预测热量</small><strong>'+fmt(y[0],1)+' <em>kcal</em></strong></div>'+
      '<div class="labelled"><small>数据标注</small><strong>'+fmt(t[0],1)+' <em>kcal</em></strong></div>'+
      '<span data-sign="'+(diff>0?'high':'low')+'">'+(diff>0?'高估 ':'低估 ')+fmt(Math.abs(diff),1)+'</span>'
    $('#nutrients').innerHTML=y.map((v,i)=>i===0?'':'<tr><th scope="row"><i style="background:'+dots[i-1]+'"></i>'+
      names[i]+'</th><td>'+fmt(v,1)+'</td><td>'+fmt(t[i],1)+'</td><td>'+fmt(Math.abs(v-t[i]),1)+'</td></tr>').join('')
    renderParts(exportMeal.data.dishes)
  }
  $('#picks').innerHTML=samples.map((s,i)=>'<button aria-label="'+s.title+'，'+labels[s.domain]+'" title="'+s.title+'" data-pick="'+i+
    '"><img alt="" width="150" height="110" src="'+s.photo+'"></button>').join('')
  controls('pick',value=>{current=Number(value);renderMeal()})
  model.addEventListener('change',renderMeal)
  $('#lookup-shortcut').addEventListener('click',()=>{
    model.value=model.value==='lookup'?previous:'lookup'
    renderMeal()
    if(model.value==='lookup' && matchMedia('(max-width:760px)').matches) $('#parts').scrollIntoView({block:'nearest'})
  })
  // Each comparison uses its own precomputed, explicitly labeled cohort.
  let domain='dfood', metric=0, study='main'
  const metrics=[...names, 'SD-NMAE']
  const descriptions={
    cafe1:'Nutrition5k 第一食堂，官方俯拍测试清单与现有餐图的交集。',
    cafe2:'Nutrition5k 第二食堂，只做跨食堂测试。',
    dfood:'DFood-TJ 去重后保留 10 名测试参与者，均未出现在训练集中。'
  }
  function chart(){
    const c=score[domain], group=c[study], paired=study==='paired'
    const standard=metric===5, precision=standard?4:2, unit=standard?'':units(metric)
    const rows=Object.entries(group).map(([key,r])=>[key,r.values[metric]]).sort((a,b)=>a[1]-b[1])
    const max=rows[rows.length-1][1], [winner,low]=rows[0]
    $('#chart-title').textContent=standard?'标准差归一化平均绝对误差':names[metric]+'平均绝对误差（'+unit+'）'
    const chart=$('#bars'), previousBars=[...chart.children]
    chart.replaceChildren(...rows.map(([key,value],i)=>{
      const row=previousBars[i]||document.createElement('div')
      row.className='bar-row'+(i===0?' best':'')
      row.setAttribute('role','listitem')
      if(!row.children.length) row.innerHTML='<span></span><span class="bar-track"><span class="bar"></span></span><strong></strong>'
      row.firstElementChild.textContent=methods[key]
      row.querySelector('.bar').style.width=(value/max*100)+'%'
      row.dataset.method=key
      row.lastElementChild.textContent=fmt(value,precision)
      return row
    }))
    const diff=paired
      ? group.lookup.values[metric]-group.joint.values[metric]
      : group.joint.values[metric]-group.resnet.values[metric]
    const comparison=paired?'查表法比直接法':'直接法比联合 ResNet-50'
    const detail=labels[domain]+'的'+(standard?' SD-NMAE':' '+metrics[metric]+' MAE')+'，'+comparison+
      (diff<0?'低 ':'高 ')+fmt(Math.abs(diff),precision)+(unit?' '+unit:'')+'。'
    const foot=domain==='dfood' && paired && metric===0?'按参与者重抽样的 95% 区间包含零，优势仍有不确定性。':
      domain==='cafe2' && !paired && metric===0?'两种联合模型的配对差值区间包含零。':domain==='dfood' && metric===1?'遮挡读数后仍保留秤体和餐具。':''
    $('#takeaway').innerHTML='<span class="winner">本组误差最低</span><strong>'+fmt(low,precision)+' <em>'+unit+'</em></strong><b>'+methods[winner]+'</b><p>'+detail+foot+'</p>'
    const count=group.joint.count
    const sampleNote=paired
      ? '直接预测与查表共同有效 '+count+' 张。'
      : study==='available'
        ? 'ResNet-50、Qwen D 和零样本分别有效 '+group.resnet.count+'、'+count+'、'+group.zero.count+' 张。'
        : '其中三种方法均有效的 '+count+' 张用于对比。'
    $('#cohort').textContent=descriptions[domain]+'输入 '+c.n+' 张。'+sampleNote
  }
  $('#metric-tabs').innerHTML=metrics.map((name,i)=>'<button data-metric="'+i+'">'+name+'</button>').join('')
  controls('domain',d=>{domain=d;chart()})
  controls('study',s=>{study=s;chart()})
  controls('metric',m=>{metric=Number(m);chart()})
  // Counterfactual examples
  controls('case',key=>$$('.case').forEach(el=>el.hidden=el.id!=='case-'+key))
  const readout=(label,number,unit)=>'<div><small>'+label+'</small><strong>'+number+' <em>'+unit+'</em></strong></div>'
  let training='masked', test='masked'
  function updateScale(){
    const state=scale.cases[training+'_'+test], mask=$('#mask')
    mask.hidden=test!=='masked'
    const [x,y,x2,y2]=scale.box
    Object.assign(mask.style,{left:x/10.8+'%',top:y/19.2+'%',width:(x2-x)/10.8+'%',height:(y2-y)/19.2+'%'})
    $('#scale-output').innerHTML=state.mass+' <em>g</em>'
    $('#scale-truth').textContent='标注 '+scale.truth+' g'
    $('#scale-stats').innerHTML=readout('平均重量误差',fmt(state.mae),'g')+readout('平均热量误差',fmt(state.kcal),'kcal')
    $('#scale-info').textContent='有效 '+state.valid+' / 477 张。'+(training==='visible'
      ? '固定原图训练的模型，仅在测试时遮住秤屏，重量误差从 5.76 g 升至 32.30 g。'
      : '遮挡训练后，遮挡测试图上的重量误差降至 13.92 g。餐具和秤体仍然可见。')
  }
  controls('training',key=>{training=key;updateScale()})
  controls('mask',key=>{test=key;updateScale()})
  $('#oil-delta').textContent='+'+fmt(oil.oil)+' kcal'
  $('#potato-delta').textContent='+'+fmt(oil.potato)+' kcal'
  $('#oil-info').textContent='查表预测为 '+fmt(oil.est)+' kcal，整餐标注为 '+fmt(oil.true)+' kcal。校正使用真实克数，只用于分析误差。'
  function oilBreakdown(){
    const corrected=oil.est+($('#add-oil').checked?oil.oil:0)+($('#fix-mass').checked?oil.potato:0)
    $('#oil-stats').innerHTML=readout('当前合计',fmt(corrected),'kcal')+readout('与标注相差',fmt(Math.abs(oil.true-corrected)),'kcal')
  }
  $$('.checks input').forEach(el=>el.addEventListener('change',oilBreakdown))
  oilBreakdown()
  $('#depth-rows').innerHTML=Object.entries(depth).map(([key,v])=>
    ['热量','重量'].map((field,i)=>'<tr><th scope="row">'+labels[key]+' · '+field+'</th>'+
      ['rgb','depth','blank'].map(k=>'<td>'+fmt(v[k][i])+'</td>').join('')+'</tr>').join('')
  ).join('')
  $('.depth-table caption').textContent='第一食堂 '+depth.cafe1.n+' 张，第二食堂 '+depth.cafe2.n+' 张 · 热量 MAE（kcal）和重量 MAE（g）'
  $('#reveal').addEventListener('input',e=>$('.depth-view').style.setProperty('--pct',e.target.value+'%'))

  // A five-round human vs. joint-Qwen guessing game. All guesses stay in memory.
  const quiz=$('#challenge'), reveal=$('#reveal-guess'), slider=$('#guess-value')
  let order, round, stage, scores
  const answer=$('#guess-result'), caption=$('#challenge-title'), image=$('#quiz-photo')
  function syncSlider(){ $('#guess-output').value=slider.value+' kcal' }
  slider.addEventListener('input',syncSlider)
  function question(){
    const s=samples[order[round]]
    stage='guess'
    $('#round').textContent='猜热量 · '+(round+1)+' / '+samples.length
    caption.textContent='这份食物有多少千卡？'
    image.src=s.photo
    image.alt=s.title
    slider.value=400
    syncSlider()
    $('#slider-box').hidden=false
    answer.textContent=''
    reveal.textContent='揭晓结果'
  }
  function start(){
    const pool=samples.map((_,idx)=>idx).filter(i=>i!==current)
    order=[]
    while(pool.length) order.push(pool.splice(Math.floor(Math.random()*pool.length),1)[0])
    order.push(current)
    round=0
    scores=[0,0]
    question()
  }
  $('#guess').addEventListener('click',()=>{start(); quiz.showModal()})
  reveal.addEventListener('click',()=>{
    if(stage==='summary'){ start();return }
    if(stage==='answer'){ round++;question();return }
    const s=samples[order[round]]
    const guess=+slider.value, t=s.truth[0], m=s.pred.joint[0]
    const a=Math.abs(guess-t), b=Math.abs(m-t)
    scores[0]+=a
    scores[1]+=b
    $('#slider-box').hidden=true
    caption.textContent=s.title+' · '+fmt(t,1)+' kcal'
    const closer=Math.abs(a-b)<.05?'这一轮打平了':a<b?'这一次，你估得更准':'这一次，模型更接近'
    answer.innerHTML='<strong>'+closer+'</strong><p>你猜了 '+guess+' kcal，相差 '+fmt(a,1)+' kcal。<br>Qwen D 估了 '+fmt(m,1)+' kcal，相差 '+fmt(b,1)+' kcal。</p>'
    stage='answer'
    reveal.textContent='下一张'
    if(round===order.length-1){
      stage='summary'
      const avg=scores.map(n=>fmt(n/order.length,1))
      answer.innerHTML+='<p>这 5 张图上，你的平均绝对误差为 '+avg[0]+' kcal，Qwen D 为 '+avg[1]+' kcal。</p>'
      reveal.textContent='再玩一次'
    }
  })
})()

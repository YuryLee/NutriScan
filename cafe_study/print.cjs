const puppeteer=require('puppeteer-core')
const {pathToFileURL}=require('node:url')
const path=require('node:path')
;(async()=>{
const [src,dest]=process.argv.slice(2)
const browser=await puppeteer.launch({executablePath:process.env.CHROME||'/usr/bin/google-chrome',headless:true,args:['--no-sandbox','--no-proxy-server','--disable-dev-shm-usage','--disable-background-networking','--disable-extensions','--no-first-run','--disable-gpu']})
try {
const page=await browser.newPage()
page.on('pageerror',e=>console.error(e.message))
await page.goto(pathToFileURL(path.resolve(src)).href,{waitUntil:'load'})
await page.emulateMediaType("print")
const geometry=await page.evaluate(async()=>{
 await document.fonts.ready
 return Array.from(document.querySelectorAll('section'),s=>{
   const rect=e=>e.getBoundingClientRect()
   return {remaining:Math.round(rect(s.querySelector('footer')).top-rect(s.querySelector('main')).bottom),
           horizontal:s.scrollWidth-s.offsetWidth}
 })
})
console.log(JSON.stringify(geometry))
if(geometry.some(p=>p.remaining<3||p.horizontal>0))throw Error('Page overflow')
await page.pdf({path:path.resolve(dest),printBackground:true,preferCSSPageSize:true,tagged:true})
}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})

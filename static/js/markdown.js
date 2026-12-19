import { E } from './dom.js';
export function citeText(t,mi,count){
  // Preserve only line-break tags; everything else is escaped before parsing.
  const src=String(t??'').replace(/<br\s*\/?\s*>/gi,'\n');
  const lines=E(src).split(/\r?\n/); let out='', inList=false;
  const inline=x=>x.split(/(`[^`]+`)/g).map(part=>part.startsWith('`')&&part.endsWith('`')?`<code>${part.slice(1,-1)}</code>`:part.replace(/\[\[(\d+)\]\]/g,'[$1]').replace(/\*\*(.+?)\*\*/g,'<strong>$1</strong>').replace(/\*(.+?)\*/g,'<em>$1</em>').replace(/\[(\d+)\]/g,(m,n)=>+n<=count?`<button class="ct" data-a="cite" data-m="${mi}" data-i="${n-1}" aria-label="Open source ${n}">[${n}]</button>`:m)).join('');
  const close=()=>{if(inList){out+='</ul>';inList=false}};
  for(let i=0;i<lines.length;i++){const line=lines[i];
    if(/^\s*\|.*\|\s*$/.test(line)&&i+1<lines.length&&/^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$/.test(lines[i+1])){
      close();const cells=x=>x.trim().replace(/^\||\|$/g,'').split('|').map(c=>c.trim());const heads=cells(line), rows=[];i+=2;
      while(i<lines.length&&/^\s*\|.*\|\s*$/.test(lines[i])){rows.push(cells(lines[i]));i++}i--;
      out+='<div class="mdtable"><table><thead><tr>'+heads.map(c=>`<th>${inline(c)}</th>`).join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+heads.map((_,j)=>`<td>${inline(r[j]||'')}</td>`).join('')+'</tr>').join('')+'</tbody></table></div>';continue;
    }
    const bullet=line.match(/^\s*(?:[-*]|•)\s+(.+)$/);if(bullet){if(!inList){out+='<ul>';inList=true}out+=`<li>${inline(bullet[1])}</li>`;continue}else close();
    const h=line.match(/^\s*(#{1,4})\s+(.+)$/);if(h){out+=`<h${h[1].length}>${inline(h[2])}</h${h[1].length}>`;continue}
    if(!line.trim()){out+='<br>';continue}out+=`<div>${inline(line)}</div>`;
  }close();return out;
}

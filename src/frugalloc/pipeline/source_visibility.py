"""Exact selected-row visibility repair; requires the original statement renderer.
Only the experiment helper h.sha is replaced by the same SHA-256 operation.
"""
import hashlib
import math
from types import SimpleNamespace
from PIL import Image, ImageDraw
h = SimpleNamespace(sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest())

def complete_panels(blocks,rendered,statement):
    """Same selected rows, font search and height extension as the earlier 50."""
    height_blocks=max(24,int(math.sqrt(3600/1.35)));width_blocks=max(36,3600//height_blocks)
    while width_blocks*height_blocks>3600:width_blocks-=1
    width,base_height=width_blocks*28,height_blocks*28
    images=[];repairs=[]
    for start in range(0,len(blocks),5):
        page=blocks[start:start+5];draw=ImageDraw.Draw(Image.new('RGB',(16,16)))
        for fs in range(25,11,-1):
            font=statement.load_font(fs);count=0;chosen=[]
            for block in page:
                rows=[]
                for row in block['rows']:
                    if row.get('gap'):rows.append(row);continue
                    spans=[(f"{int(row['line']):>5}  ",'#687386','line')]+[(v,c,row['kind']) for v,c in statement._paper_visual_tokens(row['text'])]
                    for n,sp in enumerate(statement._wrap_paper_spans(spans,draw,font,width-32)):
                        rows.append({'spans':sp,'kind':row['kind'],'continuation':n>0})
                count+=len(rows);chosen.append((block['title'],rows))
            needed=12+len(page)*(max(fs+11,25)+5)+max(fs+7,19)*count
            if needed<=base_height:break
        old=rendered/'images'/f'source_context_panel_{start//5+1:02d}.png'
        assert old.exists()
        if needed<=base_height:
            images.append({'path':str(old),'sha256':h.sha(old)});continue
        height=28*math.ceil(needed/28);im=Image.new('RGB',(width,height),'white');draw=ImageDraw.Draw(im)
        font=statement.load_font(fs);title_font=statement.load_font(max(13,fs),bold=True)
        row_height,header_height=max(fs+7,19),max(fs+11,25);y=6
        for title,rows in chosen:
            draw.rectangle((5,y,width-5,y+header_height-2),fill='#eef1f5');draw.text((12,y+2),title,fill='#202020',font=title_font);y+=header_height
            for row in rows:
                if row.get('gap'):draw.text((66,y),row['text'],fill='#80868f',font=font);y+=row_height;continue
                bg='#fff2b2' if row['kind']=='anchor' else '#eaf3ff' if row['kind'] in {'dependency','signature'} else None
                if bg:draw.rectangle((8,y,width-8,y+row_height-2),fill=bg)
                x=78. if row.get('continuation') else 12.
                for value,color,_ in row['spans']:
                    draw.text((x,y),value,fill=color,font=font);x+=draw.textlength(value,font=font)
                y+=row_height
            y+=5
        assert y+2<=height
        dest=rendered.parent.parent/'complete_source_images'/old.name;dest.parent.mkdir(exist_ok=True)
        im.save(dest,format='PNG',optimize=True);images.append({'path':str(dest),'sha256':h.sha(dest)})
        repairs.append({'original':str(old),'complete':str(dest),'needed_height':needed,'new_height':height})
    return images,repairs

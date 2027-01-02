"""重新生成 ../mold.js
   准备：Python 3.13，pip install bpy==5.3.1 scipy
   用法：cd blender && python build.py            全部重做
         cd blender && python build.py egg frog   只重做这几个"""
import glob,json,os,subprocess,sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from chars import C
for n in sys.argv[1:] or list(C):subprocess.run([sys.executable,'chars.py',n],check=True)
D={os.path.basename(f)[:-5]:json.load(open(f)) for f in sorted(glob.glob('out/*.json'))}
if set(D)!=set(C):sys.exit('还缺这些，先不带参数跑一遍：'+' '.join(sorted(set(C)-set(D))))
s='/* 奶家人的模型数据。用 Blender 捏的，由 blender/ 里的脚本导出，不要手改。 */\nconst MOLD={\n'+',\n'.join(k+':'+json.dumps(v,separators=(',',':')) for k,v in D.items())+'};\n'
open('../mold.js','w').write(s);print(len(D),'个模型',len(s)//1024,'KB')

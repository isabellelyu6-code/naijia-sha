# 奶家人模型流水线：部件 -> 体素融合 -> 抹顺 -> 分骨头 -> 上色和明暗 -> 减面 -> 导出
import bpy,math,numpy as np,base64,json,os
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix,diags
ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((np.asarray(x,float)-a)/(b-a),0,1))
def lin(h):
    c=[int(h[i:i+2],16)/255 for i in(1,3,5)];return np.array([x/12.92 if x<=.04045 else((x+.055)/1.055)**2.4 for x in c])
def catm(K,t):
    K=np.array(K,float);x=K[:,0];i=min(max(int(np.searchsorted(x,t))-1,0),len(x)-2);h=x[i+1]-x[i];u=(t-x[i])/h
    d=lambda j:(K[min(j+1,len(x)-1),1:]-K[max(j-1,0),1:])/(x[min(j+1,len(x)-1)]-x[max(j-1,0)])
    a,b=K[i,1:],K[i+1,1:];return (2*u**3-3*u*u+1)*a+(u**3-2*u*u+u)*h*d(i)+(-2*u**3+3*u*u)*b+(u**3-u*u)*h*d(i+1)
N=lambda v:np.asarray(v,float)/max(np.linalg.norm(v),1e-9)
class Clay:
    def __init__(s,bones,c):s.P=[];s.bones=dict(bones);s.c=c;s.sym=True
    def add(s,name,V,F,W,sm=1,c=None):s.P.append(dict(n=name,V=np.array(V,float),F=F,W=W,sm=sm,c=c))
    def ramp(s,t,br): # br: [(t,骨头)...]，中间平滑过渡
        if isinstance(br,str):return{br:1.}
        if t<=br[0][0]:return{br[0][1]:1.}
        for(a,x),(b,y)in zip(br,br[1:]):
            if t<=b:k=float(ss(a,b,t));return{x:1.-k,y:k} if x!=y else{x:1.}
        return{br[-1][1]:1.}
    # 躯干：K=[(高度,半宽,前深,后深,z)]；sq>1 越方
    def loft(s,name,K,br,n=80,M=100,sm=1,c=None,belly=None,cap=True,sq=1,x0=0):
        V=[];F=[];W=[];y0,y1=K[0][0],K[-1][0]
        for i in range(M+1):
            y=y0+(y1-y0)*(1-math.cos(math.pi*i/M))/2;w,f,b,z=catm(K,y);r=s.ramp(y,br)
            for j in range(n):
                a=2*math.pi*j/n;p,q=math.cos(a),math.sin(a);e=1/sq;p=math.copysign(abs(p)**e,p);q=math.copysign(abs(q)**e,q);V.append((x0+max(w,.002)*p,y,z+max(f if q>0 else b,.002)*q));g=dict(r)
                if belly:
                    yb,hb,am=belly;k=am*math.exp(-((y-yb)/hb)**2)*float(ss(.0,.8,q));g={u:v*(1-k) for u,v in g.items()};g['belly']=g.get('belly',0)+k
                W.append(g)
        for i in range(M):
            for j in range(n):F.append((i*n+j,(i+1)*n+j,(i+1)*n+(j+1)%n,i*n+(j+1)%n))
        F.append(tuple(range(n)));F.append(tuple(reversed(range(M*n,M*n+n))));s.add(name,V,F,W,sm,c)
    # 管子：K=[(x,y,z,半径,压扁,可选加宽)]，两头圆
    def tube(s,name,K,br,n=36,M=44,sm=1,c=None,up=(0,0,1),both=True,capk=(1,1)):
        K=[(i,*(tuple(k)+(1,))[:5]) for i,k in enumerate(K)];T=K[-1][0];P=[catm(K,T*i/M) for i in range(M+1)];R=[];cap=8;up=np.array(up,float)
        for i,p in enumerate(P):
            d=N(P[min(i+1,M)][:3]-P[max(i-1,0)][:3]);sd=N(np.cross(d,up));fw=N(np.cross(sd,d));R.append((p[:3],d,sd,fw,max(p[3],.002),p[4],T*i/M))
        G=[];c0,d,sd,fw,r,q,t=R[0]
        for k in range(cap,0,-1):a=math.pi/2*k/cap;G.append((c0-d*r*capk[0]*math.sin(a),sd,fw,max(r*math.cos(a),1e-4),q,t))
        G+=[(a,c1,e,r,q,t) for a,_,c1,e,r,q,t in R];c0,d,sd,fw,r,q,t=R[-1]
        for k in range(1,cap+1):a=math.pi/2*k/cap;G.append((c0+d*r*capk[1]*math.sin(a),sd,fw,max(r*math.cos(a),1e-4),q,t))
        V=[];W=[];F=[]
        for c0,sd,fw,r,q,t in G:
            g=s.ramp(t,br)
            for j in range(n):a=2*math.pi*j/n;V.append(c0+sd*(r*math.cos(a))+fw*(r*q*math.sin(a)));W.append(g)
        m=len(G)
        for i in range(m-1):
            for j in range(n):F.append((i*n+j,i*n+(j+1)%n,(i+1)*n+(j+1)%n,(i+1)*n+j))
        F.append(tuple(reversed(range(n))));F.append(tuple(range((m-1)*n,m*n)));s.both(name,V,F,W,sm,c,both)
    def both(s,name,V,F,W,sm,c,both):
        s.add(name+('L' if both else ''),V,F,W,sm,c)
        if both:
            V=np.array(V,float)*[-1,1,1];fl=lambda b:b[:-1]+'R' if b.endswith('L') else b
            s.add(name+'R',V,[tuple(reversed(f)) for f in F],[{fl(k):v for k,v in g.items()} for g in W],sm,c)
    def ball(s,name,p,r,br,sm=1,c=None,both=False,rot=None,n=40,m=28):
        V=[];F=[];W=[]
        for i in range(m+1):
            a=math.pi*(i/m)
            for j in range(n):
                b=2*math.pi*j/n;v=np.array([max(math.sin(a),1e-3)*math.cos(b)*r[0],-math.cos(a)*r[1],max(math.sin(a),1e-3)*math.sin(b)*r[2]])
                if rot is not None:v=rot@v
                V.append(v+np.array(p));W.append(s.ramp(p[1]+(-math.cos(a)*r[1]),br))
        for i in range(m):
            for j in range(n):F.append((i*n+j,(i+1)*n+j,(i+1)*n+(j+1)%n,i*n+(j+1)%n))
        F.append(tuple(range(n)));F.append(tuple(reversed(range(m*n,m*n+n))));s.both(name,V,F,W,sm,c,both)
    # 旋转体：剖面可以折回去（杯子）
    def rev(s,name,pr,br,n=96,sm=1,c=None):
        V=[];F=[];W=[];Q=[]
        for a,b in zip(pr,pr[1:]):
            m=max(1,int(math.dist(a,b)/.03));Q+=[(a[0]+(b[0]-a[0])*i/m,a[1]+(b[1]-a[1])*i/m) for i in range(m)]
        Q.append(pr[-1])
        for r,y in Q:
            g=s.ramp(y,br)
            for j in range(n):a=2*math.pi*j/n;V.append((max(r,.002)*math.cos(a),y,max(r,.002)*math.sin(a)));W.append(g)
        for i in range(len(Q)-1):
            for j in range(n):F.append((i*n+j,(i+1)*n+j,(i+1)*n+(j+1)%n,i*n+(j+1)%n))
        F.append(tuple(range(n)));F.append(tuple(reversed(range((len(Q)-1)*n,len(Q)*n))));s.add(name,V,F,W,sm,c)
    # 融成一张皮
    def fuse(s,vox=.0115,it=130,fine=7):
        bpy.ops.wm.read_factory_settings(use_empty=True);V=[];F=[];o=0
        for p in s.P:V+=[(a,-c,b) for a,b,c in p['V']];F+=[tuple(i+o for i in f) for f in p['F']];o+=len(p['V'])
        me=bpy.data.meshes.new('a');me.from_pydata(V,[],F);ob=bpy.data.objects.new('a',me);bpy.context.collection.objects.link(ob);bpy.context.view_layer.objects.active=ob;ob.select_set(True)
        m=ob.modifiers.new('r','REMESH');m.mode='VOXEL';m.voxel_size=vox;bpy.ops.object.modifier_apply(modifier=m.name);me=ob.data;n=len(me.vertices)
        X=np.empty(n*3);me.vertices.foreach_get('co',X);X=X.reshape(-1,3);X=np.stack([X[:,0],X[:,2],-X[:,1]],1);E=np.empty(len(me.edges)*2,int);me.edges.foreach_get('vertices',E);E=E.reshape(-1,2)
        A=coo_matrix((np.ones(len(E)*2),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),(n,n)).tocsr();s.A=diags(1/np.asarray(A.sum(1)).ravel())@A
        # 每块泥离得多近
        D=[];J=[]
        for p in s.P:
            d,j=cKDTree(p['V']).query(X);D.append(d);J.append(j)
        s.D=np.array(D);rig=np.array([p['sm'] for p in s.P]);hard=[i for i in range(len(rig)) if rig[i]<1]
        k=np.ones(n)
        for i in hard:k=np.minimum(k,rig[i]+(1-rig[i])*np.clip((s.D[i]-.012)/.09,0,1))
        k=k[:,None]
        for _ in range(it):X=X+.5*k*(s.A@X-X)
        for _ in range(fine):X=X+.5*(s.A@X-X)
        # 骨头
        nm=list(s.bones);W=np.zeros((n,len(nm)));u=1/(s.D+.02)**4;u/=u.sum(0)
        for i,p in enumerate(s.P):
            w=np.zeros((len(p['V']),len(nm)))
            for a,g in enumerate(p['W']):
                for b,v in g.items():w[a,nm.index(b)]=v
            W+=w[J[i]]*u[i][:,None]
        for _ in range(30):W=.5*W+.5*(s.A@W)
        s.W=W/W.sum(1,keepdims=True);s.X=X;s.me=me;s.ob=ob
        # 底色
        C=np.zeros((n,3));base=lin(s.c);u=1/(s.D+.012)**7;u/=u.sum(0)
        for i,p in enumerate(s.P):C+=(lin(p['c']) if p['c'] else base)[None]*u[i][:,None]
        s.C=C;return s
    def d(s,*pre):
        L=[s.D[i] for i,p in enumerate(s.P) if any(p['n'].startswith(a) for a in pre)];return np.min(L,0)
    def mix(s,c,k):k=np.asarray(k)[:,None];s.C=s.C*(1-k)+(lin(c) if isinstance(c,str) else c)*k
    def normals(s):
        me=s.me;me.vertices.foreach_set('co',np.stack([s.X[:,0],-s.X[:,2],s.X[:,1]],1).ravel());me.update();n=np.empty(len(me.vertices)*3);me.vertices.foreach_get('normal',n);n=n.reshape(-1,3);n=np.stack([n[:,0],n[:,2],-n[:,1]],1)
        for _ in range(3):n=.5*n+.5*(s.A@n)
        s.Nn=n/np.linalg.norm(n,axis=1,keepdims=True);return s.Nn
    # 导出：faces=目标三角数（半边），face=脸的取样窗口 (x半宽,y0,y1)
    def out(s,name,h,tris=8000,face=None,ao=1.,**meta):
        s.normals();me=s.me;ob=s.ob
        # 明暗：对着自己打光线，近处挡得越多越暗越暖
        bv=BVHTree.FromPolygons([tuple(v) for v in s.X],[tuple(p.vertices) for p in me.polygons]) if 0 else BVHTree.FromObject(ob,bpy.context.evaluated_depsgraph_get())
        if s.sym:
            import bmesh;b=bmesh.new();b.from_mesh(me);l=b.verts.layers.int.new('id')
            bmesh.ops.bisect_plane(b,geom=b.verts[:]+b.edges[:]+b.faces[:],plane_co=(0,0,0),plane_no=(-1,0,0),clear_outer=True);b.to_mesh(me);b.free();me.update()
        # 先均匀放粗一遍：又平又滑的地方直接减面会减出碎三角
        m=ob.modifiers.new('d','DECIMATE');m.ratio=min(1,tris/sum(len(p.vertices)-2 for p in me.polygons));m.use_collapse_triangulate=True;bpy.ops.object.modifier_apply(modifier=m.name);m=ob.modifiers.new('t','TRIANGULATE');bpy.ops.object.modifier_apply(modifier=m.name);me=ob.data;n=len(me.vertices)
        Y=np.empty(n*3);me.vertices.foreach_get('co',Y);Y=Y.reshape(-1,3);Y=np.stack([Y[:,0],Y[:,2],-Y[:,1]],1)
        if s.sym:
            from collections import Counter
            ec=Counter(tuple(sorted(e)) for p in me.polygons for e in p.edge_keys);bd={v for e,c in ec.items() if c==1 for v in e};bd=np.array(sorted(bd));print('接缝最远',float(np.abs(Y[bd,0]).max()));Y[np.abs(Y[:,0])<.0035,0]=0;Y[bd,0]=0
        I=np.array([list(p.vertices) for p in me.polygons]).ravel()
        kd=cKDTree(s.X);d,j=kd.query(Y,k=6);w=1/(d+1e-3)**2;w/=w.sum(1,keepdims=True);g=lambda A:(A[j]*w[...,None]).sum(1)
        Nn=g(s.Nn);C=g(s.C);W=g(s.W);bl=s.belly(Y) if getattr(s,'belly',None) else None
        if s.sym:
            nm=list(s.bones);e=Y[:,0]==0;Nn[e,0]=0;mi=[nm.index(b[:-1]+'R' if b.endswith('L') else b[:-1]+'L' if b.endswith('R') and b!='R' and b[:-1]+'L' in nm else b) for b in nm];W[e]=(W[e]+W[e][:,mi])/2
        Nn/=np.linalg.norm(Nn,axis=1,keepdims=True)
        H=[]
        for i in range(56): # 余弦分布
            u=(i+.5)/56;a=i*2.399963;r=math.sqrt(u);H.append((r*math.cos(a),r*math.sin(a),math.sqrt(1-u)))
        L=.62*h/2.7;O=np.zeros(n)
        for i in range(n):
            q=Vector((Nn[i,0],-Nn[i,2],Nn[i,1]));t=q.orthogonal().normalized();bt=q.cross(t);p=Vector((Y[i,0],-Y[i,2],Y[i,1]))+q*.012;a=0
            for x,y,z in H:
                r=bv.ray_cast(p,t*x+bt*y+q*z,L)[3]
                if r is not None:a+=1-(r/L)**1.0
            O[i]=a/len(H)
        # 顶光的软影：像棚里头顶一大块柔光箱，下巴、胳膊、肚子底下被挡住的地方记成透出来的暖橙
        key=Vector((0,-.5,.87)).normalized();t=key.orthogonal().normalized();bt=key.cross(t);SH=np.zeros(n);KR=[]
        for i in range(36):
            r=.62*math.sqrt((i+.5)/36);a=i*2.399963;KR.append((key+t*r*math.cos(a)+bt*r*math.sin(a)).normalized())
        for i in range(n):
            q=Vector((Nn[i,0],-Nn[i,2],Nn[i,1]));p=Vector((Y[i,0],-Y[i,2],Y[i,1]))+q*.014;a=0
            for v in KR:
                if q.dot(v)>.02:
                    d=bv.ray_cast(p,v,L*1.9)[3]
                    if d is not None:a+=1-.5*d/(L*1.9)
            SH[i]=a/len(KR)
        # 沿网格抹两遍，去掉颗粒
        E=np.array([e.vertices[:] for e in me.edges]);A=coo_matrix((np.ones(len(E)*2),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),(n,n)).tocsr();A=diags(1/np.maximum(np.asarray(A.sum(1)).ravel(),1))@A
        for _ in range(3):O=.5*O+.5*(A@O)
        for _ in range(8):SH=.5*SH+.5*(A@SH)
        q=np.clip(1-O*1.15*ao,.25,1);gy=1-np.clip(1-Y[:,1]/h*1.15,0,1)*.42
        C=C*np.stack([.94+.06*q,(.80+.20*q)*(.86+.14*gy),(.50+.50*q)*(.62+.38*gy)],1)*(1-np.clip(SH,0,1)[:,None]*np.where((C[:,1]<.55*C[:,0])[:,None],[.16,.40,.44],[.16,.38,.72])*ao)
        W=np.pad(W,((0,0),(0,max(0,4-W.shape[1]))));lo,hi=Y.min(0),Y.max(0);b4=lambda a:base64.b64encode(a.tobytes()).decode();T=np.argsort(-W,1)[:,:4];w4=np.take_along_axis(W,T,1);w4/=w4.sum(1,keepdims=True)
        D=dict(n=n,sym=int(s.sym),h=h,lo=[round(float(v),5) for v in lo],hi=[round(float(v),5) for v in hi],b=list(s.bones),
          p=b4(np.round((Y-lo)/(hi-lo)*65535).astype('<u2')),q=b4(np.round(Nn*127).astype('i1')),c=b4(np.round(np.sqrt(np.clip(C,0,1))*255).astype('u1')),s=b4(T.astype('u1')),w=b4(np.round(w4*255).astype('u1')),i=b4(I.astype('<u2')))
        if bl is not None:D['y']=b4(np.round(np.clip(np.stack([1-bl[0]/2,bl[1],np.full(n,bl[2])],1),0,1)*255).astype('u1'))
        if face:
            fw,y0,y1=face;K=72;Z=np.full((K,K),np.nan)
            for a in range(K):
                for b in range(K):
                    r=bv.ray_cast(Vector((-fw+2*fw*b/(K-1),-4,y0+(y1-y0)*a/(K-1))),Vector((0,1,0)))[0]
                    if r:Z[a,b]=-r.y
            bad=np.isnan(Z)
            if bad.any():
                P=np.argwhere(~bad);d,j=cKDTree(P).query(np.argwhere(bad));Z[bad]=Z[tuple(P[j].T)]-d*.05
            D['face']=[fw,y0,y1,K];z0,z1=float(Z.min()),float(Z.max());D['fz']=[z0,z1];D['f']=b4(np.round((Z-z0)/(z1-z0+1e-9)*65535).astype('<u2'))
        D.update(meta);os.makedirs('out',exist_ok=True);json.dump(D,open(f'out/{name}.json','w'),separators=(',',':'));print(name,'顶点',n,'三角',len(I)//3,'KB',os.path.getsize(f'out/{name}.json')//1024,flush=True)
def mir(B):
    o={}
    for k,v in B.items():
        o[k]=v
        if k.endswith('L'):o[k[:-1]+'R']=(-v[0],v[1],v[2],v[3][:-1]+'R' if v[3].endswith('L') else v[3])
    return o

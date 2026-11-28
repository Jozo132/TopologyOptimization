// Original portable matrix-free Galerkin MGPCG kernels. All iteration vectors stay on device.
struct Params { op:u32, level:u32, a:u32, b:u32, c:u32, count:u32, mode:u32, omega:f32 }
@group(0) @binding(0) var<uniform> q: Params;
@group(0) @binding(1) var<storage,read> coef: array<f32>;
@group(0) @binding(2) var<storage,read> grid_data: array<u32>;
@group(0) @binding(3) var<storage,read_write> v: array<f32>;
@group(0) @binding(4) var<storage,read_write> partial: array<f32>;
@group(0) @binding(5) var<storage,read_write> scalars: array<f32>;
fn m(l:u32,i:u32)->u32 { return grid_data[l*16u+i]; }
fn shape(l:u32)->vec3<u32> {return vec3(m(l,1u)+1u,m(l,2u)+1u,select(1u,m(l,3u)+1u,m(l,0u)==3u));}
fn cells(l:u32)->vec3<u32> {return vec3(m(l,1u),m(l,2u),m(l,3u));}
fn xyz(i:u32,s:vec3<u32>)->vec3<u32> {return vec3(i%s.x,(i/s.x)%s.y,i/(s.x*s.y));}
fn index(p:vec3<u32>,s:vec3<u32>)->u32 {return p.x+s.x*(p.y+s.y*p.z);}
fn corner(i:u32)->vec3<u32> {var t=array<vec3<u32>,8>(vec3(0u,0u,0u),vec3(1u,0u,0u),vec3(1u,1u,0u),vec3(0u,1u,0u),vec3(0u,0u,1u),vec3(1u,0u,1u),vec3(1u,1u,1u),vec3(0u,1u,1u));return t[i];}
fn project(l:u32,node:u32,x:vec3<f32>)->vec3<f32> {
 let id=grid_data[m(l,10u)+node]; if id==0u {return x;}
 let p=m(l,9u)+id*9u;
 return vec3(dot(vec3(coef[p],coef[p+1u],coef[p+2u]),x),dot(vec3(coef[p+3u],coef[p+4u],coef[p+5u]),x),dot(vec3(coef[p+6u],coef[p+7u],coef[p+8u]),x));
}
fn load(l:u32,base:u32,node:u32)->vec3<f32> {let d=m(l,0u);let i=base+node*d;var x=vec3(v[i],v[i+1u],0.);if d==3u {x.z=v[i+2u];}return project(l,node,x);}
fn put(l:u32,base:u32,node:u32,x:vec3<f32>) {let d=m(l,0u);let i=base+node*d;let y=project(l,node,x);v[i]=y.x;v[i+1u]=y.y;if d==3u {v[i+2u]=y.z;}}
fn aw(n:u32,c:u32,i:u32)->f32 {
 let center=min(2u*c,n);if i==center {return 1.;}
 if i<center && c>0u {let left=min(2u*(c-1u),n);if i>left {return f32(i-left)/f32(center-left);}}
 if i>center && center<n {let right=min(2u*(c+1u),n);if i<right {return f32(right-i)/f32(right-center);}}
 return 0.;
}
fn weight(l:u32,c:vec3<u32>,p:vec3<u32>)->f32 {let n=cells(l);var w=aw(n.x,c.x,p.x)*aw(n.y,c.y,p.y);if m(l,0u)==3u {w*=aw(n.z,c.z,p.z);}return w;}
@compute @workgroup_size(128)
fn nodes(@builtin(global_invocation_id) g:vec3<u32>) {
 let i=g.x;let l=q.level;let d=m(l,0u);if i>=m(l,4u) || scalars[7]!=0. {return;}
 let s=shape(l);let p=xyz(i,s);let n=cells(l);let corners=select(4u,8u,d==3u);
 if q.op==0u {
  var result=vec3(0.);let nd=corners*d;
  for(var c=0u;c<corners;c++) {
   let local=corner(c);if any(p<local) {continue;}let cell=p-local;if any(cell>=n) {continue;}
   let ci=index(cell,n);var scale=1.;var k=m(l,6u);if m(l,7u)!=0xffffffffu {scale=coef[m(l,7u)+ci];}else{k+=ci*nd*nd;}if scale==0. {continue;}
   var ue:array<f32,24>;
   for(var j=0u;j<corners;j++){let x=load(l,q.a,index(cell+corner(j),s));for(var a=0u;a<d;a++){ue[j*d+a]=x[a];}}
   for(var a=0u;a<d;a++){var value=0.;let row=k+(c*d+a)*nd;for(var j=0u;j<nd;j++){value+=coef[row+j]*ue[j];}result[a]+=scale*value;}
  }
  put(l,q.b,i,result);return;
 }
 if q.op==1u {
  let j=m(l,8u)+9u*i;let r=load(l,q.b,i)-load(l,q.c,i);
  let step=vec3(dot(vec3(coef[j],coef[j+1u],coef[j+2u]),r),dot(vec3(coef[j+3u],coef[j+4u],coef[j+5u]),r),dot(vec3(coef[j+6u],coef[j+7u],coef[j+8u]),r));
  put(l,q.a,i,load(l,q.a,i)+q.omega*step);return;
 }
 if q.op==2u {
  // restriction: dispatch on coarse nodes; q.a is fine residual, q.b coarse rhs.
  let f=l-1u;let nf=cells(f);let center=min(p*2u,nf);let lo=vec3(select(0u,center.x-1u,p.x>0u),select(0u,center.y-1u,p.y>0u),select(0u,center.z-1u,p.z>0u));
  let hi=min(center+vec3(1u),nf);var sum=vec3(0.);
  for(var z=lo.z;z<=select(0u,hi.z,d==3u);z++){for(var y=lo.y;y<=hi.y;y++){for(var x=lo.x;x<=hi.x;x++){
   let at=vec3(x,y,z);sum+=weight(f,p,at)*load(f,q.a,index(at,shape(f)));
  }}}
  put(l,q.b,i,sum);return;
 }
 if q.op==3u {
  let cn=cells(l+1u);var low=p/2u;for(var a=0u;a<d;a++){if p[a]==n[a] {low[a]=cn[a];}}if d==2u {low.z=0u;}
  var sum=vec3(0.);for(var c=0u;c<corners;c++){let at=low+corner(c);if any(at>cn) {continue;}sum+=weight(l,at,p)*load(l+1u,q.a,index(at,shape(l+1u)));}
  put(l,q.b,i,load(l,q.b,i)+sum);return;
 }
 if q.op==4u { // vector copy/zero/residual
  var out=vec3(0.);if q.mode==1u {out=load(l,q.a,i);}if q.mode==2u {out=load(l,q.a,i)-load(l,q.c,i);}put(l,q.b,i,out);return;
 }
 if q.op==5u { // coarsest inverse
  var out=vec3(0.);for(var a=0u;a<d;a++){let row=m(l,11u)+(i*d+a)*m(l,5u);var sum=0.;for(var j=0u;j<m(l,5u);j++){sum+=coef[row+j]*v[q.a+j];}out[a]=sum;}put(l,q.b,i,out);return;
 }
 if q.op==7u {put(l,q.b,i,load(l,q.a,i)+scalars[5]*load(l,q.b,i));return;}
 if q.op==8u {put(l,q.a,i,load(l,q.a,i)+scalars[4]*load(l,q.b,i));put(l,m(0u,13u),i,load(l,m(0u,13u),i)-scalars[4]*load(l,q.c,i));return;}
}
var<workgroup> reduction:array<f32,128>;
@compute @workgroup_size(128)
fn dots(@builtin(global_invocation_id) g:vec3<u32>,@builtin(local_invocation_index) tid:u32,@builtin(workgroup_id) group:vec3<u32>) {
 var value=0.;if g.x<q.count && scalars[7]==0. {value=v[q.a+g.x]*v[q.b+g.x];}reduction[tid]=value;workgroupBarrier();
 for(var stride=64u;stride>0u;stride/=2u){if tid<stride {reduction[tid]+=reduction[tid+stride];}workgroupBarrier();}if tid==0u {partial[group.x]=reduction[0];}
}
@compute @workgroup_size(128)
fn reduce(@builtin(local_invocation_index) tid:u32) {
 var value=0.;for(var i=tid;i<q.count;i+=128u){value+=partial[i];}reduction[tid]=value;workgroupBarrier();
 for(var stride=64u;stride>0u;stride/=2u){if tid<stride {reduction[tid]+=reduction[tid+stride];}workgroupBarrier();}
 if tid==0u && scalars[7]==0. {
  let value=reduction[0];
  if q.mode==0u {scalars[0]=value;scalars[5]=select(0.,value/scalars[1],scalars[1]>0.);}
  if q.mode==1u {scalars[2]=value;scalars[4]=scalars[0]/value;}
  if q.mode==2u {scalars[3]=value;scalars[1]=scalars[0];scalars[9]+=1.;if value<=scalars[6] {scalars[7]=1.;}}
  if value<0. || value!=value || (q.mode!=2u && value<=0.) {scalars[8]=1.;scalars[7]=1.;}
 }
}

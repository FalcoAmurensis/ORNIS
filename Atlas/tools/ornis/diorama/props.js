/* Terrarium furnishings. Local x/y span the ground, z grows from the root.
   All jitter comes from the planting site's seed, never from the view. */
window.DioramaProps = (() => {
  "use strict";
  const { sin, cos, PI } = Math;
  const turn = PI * 2, golden = PI * (3 - Math.sqrt(5));
  const snow = "#e6f1eb", bark = "#905537", twig = "#6c4334";
  // Height, crown radius, spring / summer / autumn / winter foliage.
  // Bare branches are built from the very same forks that carry the leaves.
  const trees = {
    broadleaf_tree: [88, 38, "#96bd51", "#70a03e", "#e99437"],
    conifer_tree:   [96, 32, "#599e65", "#377e55", "#53804d", "#387569"],
    evergreen_tree: [81, 34, "#62a458", "#478942", "#638540", "#3b7658"],
    fruit_tree:     [72, 32, "#a5c955", "#88ac42", "#b0a83a"],
    cherry_tree:    [82, 39, "#f3a0ae", "#76aa47", "#de7335"],
    red_pine_tree:  [78, 42, "#81ac46", "#49874e", "#6f8c40", "#407a63"],
    fir_tree:       [103, 27, "#67a689", "#3c8768", "#4e8063", "#467f77"],
    larch_tree:     [99, 32, "#a4ca61", "#78a54e", "#efb63a"],
    juniper_tree:   [72, 33, "#729c53", "#398563", "#547c52", "#326a5a"],
    birch_tree:     [99, 28, "#b0cf5b", "#82b658", "#eac544"],
    zelkova_tree:   [91, 43, "#99bb4d", "#5c913e", "#d56a30"],
    willow_tree:    [84, 38, "#bad76a", "#81b14c", "#d5a739"],
    ginkgo_tree:    [99, 33, "#b1c952", "#90ac39", "#f6ce30"],
    maple_tree:     [73, 39, "#e68073", "#ab4652", "#e44826"],
    magnolia_tree:  [76, 32, "#e6dcc4", "#579c4d", "#b08a38"],
    persimmon_tree: [75, 34, "#93bc43", "#70a142", "#db8b2b"],
    camellia_tree:  [70, 29, "#4d8d55", "#33794e", "#417f4f", "#35775a"],
  };

  function mix(a,b,t) {
    const u = parseInt(a.slice(1),16), v = parseInt(b.slice(1),16);
    let color = 0;
    for (let k=0; k<24; k+=8)
      color |= Math.round(((u>>k)&255)*(1-t) + ((v>>k)&255)*t) << k;
    return "#" + color.toString(16).padStart(6,"0");
  }

  function foliage(color) {
    return [mix(color,"#163440",.42), mix(color,"#284838",.16), color,
            mix(color,"#fff38d",.28), mix(color,"#fff9c7",.58)];
  }

  function draw(g,p,env,random) {
    const {key} = p;
    const spring = env.season==="spring", autumn = env.season==="autumn";
    const winter = env.season==="winter", summer = env.season==="summer";
    const condition = p.condition ?? 1;
    const dust = env.snow ? ({deep:1,thin:.65,thaw:.36}[env.snowStage] ?? .75) : 0;
    const {ball,stick,dot,rock} = g;
    const pick = list => list[Math.floor(random()*list.length)];
    const jitter = r => (random()*2-1)*r;

    function flower(x,y,z,r,color) {
      for (let i=0;i<5;i++) {
        const a = i*turn/5;
        ball(x+r*.55*cos(a),y+r*.42*sin(a),z-r*.45*sin(a),r*.5,r*.46,r*.48,color);
      }
      dot(x,y+r*.37,z+r*.38,r*.34,"#ffc54a");
    }

    // Overlapping lobes give the volume scalloped outlines at either pitch.
    // The small leaf planes break up the large flat areas of the cel shading.
    function cluster(x,y,z,r,h,c,n) {
      ball(x,y,z-h*.15,r*.90,r*.83,h*.86,c[0]);
      ball(x,y,z+h*.12,r*.76,r*.72,h*.96,c[2]);
      const phase = turn*random(), crown = n>4;
      for (let i=0;i<n;i++) {
        const a = phase+i*turn/n;
        const dx = cos(a), dy = sin(a), s = r*(.32+random()*.25);
        const u = x+dx*r*.65, v = y+dy*r*.61, w = z+h*jitter(.37);
        const lit = w>z || dx<-.3;
        ball(u,v,w,s,s*.9,h*.7,c[lit ? 2 : 1]);
        ball(u-s*.18,v,w+h*.42,s*.76,s*.68,h*.44,c[lit ? 3 : 2]);
        // Broken sprays of light on the exposed sides of each lobe.
        if (crown) {
          const tip = u+dx*s*.75, edge = v+dy*s*.74;
          ball(tip,edge,w+h*.36,s*.45,s*.36,h*.23,c[lit ? 3 : 2]);
          ball(tip-dy*1.8,edge+dx*1.8,w+h*.52,1.9,1.3,1.6,c[lit ? 4 : 3]);
        }
        ball(u-s*.43,v+s*.18,w+h*.81,s*.36,s*.21,h*.15,c[lit ? 4 : 3]);
        if (dust && (i%3)/3<dust)
          ball(u,v,w+h*.74,s*.85*dust,s*.84*dust,h*.28*dust,snow);
      }
      if (dust) ball(x,y,z+h*.95,r*.7*dust,r*.68*dust,h*.29*dust,snow);
      else {
        ball(x-r*.17,y,z+h*.89,r*.48,r*.42,h*.34,c[3]);
        if (crown) for (let i=0;i<5;i++) {
          const a = phase+golden*i;
          ball(x+r*(.33*cos(a)-.2),y+r*.33*sin(a),z+h*1.1,
               r*.18,r*.12,h*.12,c[i%2 ? 3 : 4]);
        }
      }
    }

    function tree() {
      const spec = trees[key], h = spec[0]*(1+jitter(.055)), r = spec[1]*(1+jitter(.075));
      const pine = key==="red_pine_tree", twisted = pine || key==="juniper_tree";
      const spire = ["conifer_tree","larch_tree","fir_tree"].includes(key);
      const birch = key==="birch_tree", narrow = birch || key==="ginkgo_tree";
      const willow = key==="willow_tree", redFruit = key==="persimmon_tree";
      const cherry = key==="cherry_tree" && spring;
      const wood = birch ? "#e4ddbe" : pine ? "#a45232" : twisted ? "#c5aa81" : bark;
      const base = spec[2+["spring","summer","autumn","winter"].indexOf(env.season)];
      const buds = cherry && env.bloomStage==="buds";
      const leaves = base && !buds && condition>.12;
      const color = foliage(mix(base || "#928252","#ad7441",.62*(1-condition)));
      const trunk = (key==="zelkova_tree" ? 8 : narrow ? 4 : 6);
      const lean = jitter(twisted ? 13 : spire || narrow ? 2 : 6);
      const bend = twisted ? (lean<0 ? 10 : -10) : lean*.38;
      const fork = h*(spire ? .24 : .34), top = h*(spire ? .97 : .78);
      const phase = turn*random();
      for (let i=0;i<5;i++) {
        const a = phase+i*turn/5;
        stick(0,0,8,cos(a)*trunk*2.2,sin(a)*trunk*2.2,0,trunk*.68,1.3,wood);
      }
      stick(0,0,0,bend,0,fork,trunk,trunk*.78,wood);
      stick(bend,0,fork,lean,0,top,trunk*.81,1.4,wood);
      stick(-trunk*.45,trunk*.74,2,bend-trunk*.41,trunk*.61,fork*.91,1.4,.55,
            birch ? "#f9eed6" : "#ba8043");
      if (birch) for (let i=0;i<10;i++) {
        const z = 5+i*5, x = lean*z/h, y = 3.7-z*.027;
        stick(x-2,y,z,x+.47+i%3,y,z+.65,.7,.48,"#544336");
      }

      // Concentric sprays, with progressively shorter and steeper leaders.
      // Larch keeps its woody scaffolding in winter.
      if (spire) {
        const tiers = key==="fir_tree" ? 6 : 5;
        for (let i=0;i<tiers;i++) {
          const f = i/tiers, z = h*(.22+.70*f), s = r*(1-.82*f), x = f*lean;
          if (leaves) ball(x,0,z+6,s*.69,s*.69,12,color[1]);
          for (let j=0;j<8;j++) {
            const a = phase+i*golden+j*turn/8, dx=cos(a)*s, dy=sin(a)*s;
            const dz = jitter(2)-2, u = x+dx, v = dy, w = z+dz;
            stick(x,0,z+7,u,v,w,2,.72,twig);
            if (leaves) {
              stick(x,0,z+9,u,v,w,9-3*f,1.25,color[1+(j%2)]);
              stick(x+dx*.29,dy*.29,z+10,u,v,w+1,6-2*f,1.2,color[2+(j%3===0)]);
              for (const side of [-1,1]) {
                const bx = dx*.69-side*dy*.17, by = dy*.69+side*dx*.17;
                ball(x+bx,by,z+2,5.4-1.7*f,5.4-1.7*f,4,color[1+(side===1)]);
                if (!dust) ball(x+bx*1.16,by*1.16,z+3,3.1,3.1,2.5,color[3]);
              }
              ball(u,v,w+1,2.2,2.2,2.2,color[3]);
            }
            if (dust) stick(x+dx*.33,dy*.33,z+(leaves ? 14-3*f : 6),u,v,w+2,
                            (leaves ? 4 : 2)*dust,1,snow);
            if (autumn && key==="fir_tree" && j%4===0)
              ball(u,v,w+3,1.7,1.7,3.5,"#71526b");
          }
        }
        if (leaves) stick(lean,0,h-17,lean,0,h,7,1,dust ? snow : color[3]);
      } else {
        const count = twisted ? 6 : 8;
        // Compute the forks first so changing seasons cannot shift the trunk.
        const forks = Array.from({length:count},(_,i)=>{
          const a = phase+i*golden, f = i/(count-1);
          const spread = i===count-1 ? 0 : r*(.62-.22*f+jitter(.08));
          return [lean*f+cos(a)*spread,sin(a)*spread,h*(.49+.35*f+jitter(.035)),
                  r*(.42+jitter(.07)),a,f];
        });
        for (const [x,y,z,s,a,f] of forks) {
          const x0 = bend+(lean-bend)*f, y0 = y*.6, z0 = fork+f*h*.29;
          const elbow = x*.7+x0*.3;
          stick(x0,0,z0,elbow,y0,z0+8,3.3,2.4,wood);
          stick(elbow,y0,z0+8,x,y,z,2.5,1.3,wood);
          if (dust) stick(x0,0,z0+3,elbow,y0,z0+10,2*dust,1.3*dust,snow);
          if (leaves) {
            const bloom = cherry && (env.bloomStage==="early" || env.bloomStage==="falling");
            const radius = bloom ? s*.75 : s;
            const height = narrow ? 17 : twisted ? 8 : 12.5;
            cluster(x,y,z,radius,height,color,willow || cherry || key==="magnolia_tree" || key==="camellia_tree" ? 5 : 6);
            if ((key==="magnolia_tree" && spring) || cherry || (key==="camellia_tree" && (winter || spring))) {
              for (let i=0;i<2;i++)
                flower(x+jitter(s*.6),y+i*s*.65,z+height*(1.12-.3*i),3.9,
                       cherry ? "#fff0ed" : spring && key==="magnolia_tree" ? "#fffcea" : "#e73737");
            }
            if (((key==="fruit_tree" || redFruit) && (summer || autumn)) || (key==="juniper_tree" && autumn)) {
              const fruit = key==="juniper_tree" ? "#7564a1" :
                redFruit ? (summer ? "#ced345" : "#ff7424") : "#ee3c21";
              for (let i=0;i<3;i++) {
                const u = x+jitter(s*.55), v = y+s*.86, w = z+jitter(4);
                ball(u,v,w,2.85,2.7,2.8,fruit);
                dot(u-1,v+1.5,w+1.75,.93,"#fff2b3");
              }
            }
          } else {
            for (let i=0;i<4;i++) {
              const u = x+s*cos(a+i*golden), v = y+s*sin(a+i*golden), w = z+9+jitter(5);
              stick(x,y,z-1,u,v,w,1.5,.68,twig);
              stick((u+x)/2,(v+y)/2,(z+w)/2,u-3,v+3,w+4,.9,.5,twig);
              if (dust) stick(x,y,z+1,u,v,w+1,1.4*dust,.8*dust,snow);
              if (redFruit && !i) ball(u,v,w-2,3,3,2.8,"#ee541c");
              if (buds || key==="magnolia_tree") ball(u,v,w,1.6,1.6,2.4,buds ? "#ef8892" : "#d3b99a");
            }
          }
          if (willow) for (let i=0;i<6;i++) {
            const dx = cos(a+i)*s*.84, dy = sin(a+i)*s*.84;
            const end = z-18-random()*21;
            stick(x,y,z,x+dx,y+dy,z-3,1.1,1,twig);
            stick(x+dx,y+dy,z-3,x+dx*1.22,y+dy*1.22,end,
                  leaves ? 2.35 : .8,.53,leaves ? color[1+i%3] : twig);
          }
        }
      }
      if (p.accessory) {
        const [name,dx,dy] = p.accessory;
        if (name==="stick_nest" || (name==="hanging_nest" && (spring || summer))) {
          const z = dy*h+(name==="hanging_nest" ? 13 : 0);
          stick(bend,0,fork,dx*r*2,6,z,2.4,1.25,wood);
        }
        detail(name,dx*r*2,6,dy*h);
      }
    }

    function detail(name,x=0,y=0,z=0) {
      if (name==="blossom" || name==="twig_branch" || name==="high_perch" || name==="overwater_perch") {
        if (name==="blossom" && !spring && p.accessory) return;
        const high = name==="high_perch", rise = high ? 24 : 8;
        const length = name==="overwater_perch" ? 34 : 21;
        const sx = p.accessory ? 0 : x, end = x+(x<0 ? -1 : 1)*length;
        stick(sx,y,z,end,y-7,z+rise,high ? 3.5 : 2.3,.85,bark);
        stick((sx+end)/2,y-3.5,z+rise/2,end*.45,y-5,z+rise+5,1.65,.76,twig);
        stick((sx+end)/2,y-3.5,z+rise/2,end*.87,y+4,z+rise*.56,1.35,.63,twig);
        if (name==="blossom") {
          flower(end,y-7,z+rise,4,"#ffb0ad");
          flower(end*.45,y-5,z+rise+5,3,"#fff5e0");
        } else if (name==="twig_branch" && !winter) {
          for (let i=0;i<3;i++) ball(end+i-2,y-6+i,z+rise+i,3.7,2,1.7,i%2 ? "#a8bd4a" : "#739238");
        }
      } else if (name==="cone" || name==="mast") {
        const cone = name==="cone";
        ball(x,y,z+2,2.7,2.5,cone ? 4 : 3,"#b47237");
        for (let i=0;i<(cone ? 6 : 1);i++)
          ball(x+cos(i)*(cone ? 1.4 : 0),y+sin(i),z+4-.74*i,2.7,2.5,1.1,twig);
      } else if (name==="ant_patch") {
        rock(x,y,z+1,8,5,2,"#b38250");
        ball(x,y,z+2,2,2,1,"#512f29");
        for (let i=0;i<6;i++) dot(x+jitter(6),y+jitter(4),z+3,.89,"#332e28");
      } else if (name==="stick_nest" || name==="mud_nest" || name==="hanging_nest") {
        const hanging = name==="hanging_nest";
        if (hanging && !spring && !summer && p.accessory) return;
        if (hanging) stick(x,y,z+4,x,y,z+13,.9,.65,twig);
        ball(x,y,z+3,7,6,hanging ? 6 : 4,name==="mud_nest" ? "#956947" : "#bb8d48");
        ball(x,y+(hanging ? 5 : 0),z+6,4,3,1.8,"#503321");
        if (name==="stick_nest") for (let i=0;i<9;i++) {
          const a = turn*i/9;
          stick(x+7*cos(a),y+7*sin(a),z+4,x+8*cos(a+1.4),y+8*sin(a+1.4),z+6,.92,.77,i%2 ? twig : "#d5a162");
        }
      }
    }

    function wood() {
      const log = key==="fallen_log", hollow = key==="hollow_trunk";
      const z = log ? 6 : hollow ? 37 : 44, x = log ? 23 : 3;
      const woodColor = key==="snag" ? "#a48867" : bark;
      stick(log ? -11 : 0,log ? -7 : 0,log ? 6 : 0,x,4,z,8,5.8,woodColor);
      if (log) {
        ball(x+1,4.8,z,2,5.2,5.2,"#dfab65");
        ball(x+2.2,5.4,z,1.6,3.3,3.4,twig);
        stick(4,0,6,9,1,17,3.4,1.8,woodColor);
      } else {
        ball(x,4,z,5.9,5.8,1.5,"#dcab68");
        stick(1,2,17,16,3,29,4,1.3,woodColor);
        stick(2,3,29,-9,-4,38,3.8,2,woodColor);
        if (hollow) {
          ball(1,8,24,5,3,6,"#b47e43");
          ball(1,10,24,3.7,2.1,4.5,"#382422");
        }
      }
      if (dust) {
        ball(x,4,z+(log ? 6 : 2),6*dust,6*dust,2*dust,snow);
        if (log) stick(-10,-7,12,20,3,12,5*dust,4*dust,snow);
      }
      if (p.accessory) detail(p.accessory[0],p.accessory[1]*32,7,p.accessory[2]*z);
    }

    function scrub() {
      const thorn = key==="thorn_scrub";
      const c = foliage(winter ? "#728454" : autumn ? "#ad8039" : thorn ? "#47865b" : "#7fa83a");
      for (let i=-1;i<=1;i++) {
        const x = i*10, h = i ? 7 : 11;
        if (thorn) stick(0,0,0,x*1.5,1,h+9,2,.58,twig);
        if (!thorn || !winter) cluster(x,i*1.5,h,9,7,c,4);
        else stick(0,0,0,x*1.7,-7,h+4,1.5,.7,twig);
        if (thorn) for (let j=0;j<4;j++) ball(x+jitter(4),7,h+4+jitter(3),1.7,1.7,1.6,"#e54829");
        else if (spring || summer) flower(x+2,4,h+6,2.55,spring ? "#fff8d6" : "#ffb542");
      }
    }

    function grass() {
      const reed = key==="reed_clump", fern = key==="fern_patch";
      const soft = winter || autumn;
      const blades = soft ? ["#9f743d","#bd964b","#d6b265"] :
                     fern ? ["#337962","#579741","#88ba46"] : ["#668f3f","#8fa53a","#a8bf49"];
      for (let i=0;i<(fern ? 7 : 15);i++) {
        const a = golden*i, x = cos(a)*(fern ? 11 : 8)*(.35+random()*.65), y = sin(a)*8*(.35+random()*.65);
        const z = (fern ? 15 : reed ? 31 : 20)*(.57+random()*.6);
        const end = x*(fern ? 1.6 : 1.42)+3, leaf = pick(blades);
        stick(x*.55,y*.55,0,end,y,z,fern ? 1.2 : 1.45,.55,leaf);
        if (fern) {
          for (let j=1;j<=3;j++) for (const side of [-1,1]) {
            const f = .23*j;
            const u = x*.55*(1-f)+end*f, v = y*(.55+.45*f);
            stick(u,v,z*f,u-side*sin(a)*4,v+side*cos(a)*4,z*f+2,1.64,.62,leaf);
          }
        } else if (i%3===0) {
          stick(end,y,z-2,end+1,y,z+4,1.65,1.16,reed ? "#a15d30" : "#edd57c");
          if (dust) dot(end+1,y,z+4,1.55,snow);
        }
      }
    }

    if (trees[key]) tree();
    else if (["fallen_log","snag","hollow_trunk"].includes(key)) wood();
    else if (key==="dense_scrub" || key==="thorn_scrub") scrub();
    else if (["tall_grass","reed_clump","fern_patch"].includes(key)) grass();
    else if (key==="aquatic_plants") {
      for (let i=0;i<6;i++) ball(jitter(10),jitter(7),1,4.8,3.9,.95,pick(["#81a444","#60954b"]));
      if (!winter) flower(2,0,3,4,"#fff4ce");
    } else if (key==="crevice_rock" || key==="cut_bank") {
      const bank = key==="cut_bank";
      for (let i=-1;i<=1;i++) {
        const x = i*10, y = jitter(3), h = bank ? 14 : i ? 6 : 10;
        rock(x,y,h*.46,bank ? 10 : 9,9,h,bank ? "#ab7348" : pick(["#818883","#8b8a84","#77868b"]));
        if (dust || bank || i===-1) ball(x,y,h*1.29,7,6,2.6,dust ? snow : "#8ba33f");
      }
    } else if (key==="fence_post" || key==="utility_wire") {
      const pole = key==="utility_wire", z = pole ? 61 : 23;
      stick(0,0,0,0,0,z,3.75,3.21,bark);
      ball(0,0,z,3.35,3.35,1.2,dust ? snow : "#edbf7a");
      if (pole) {
        stick(-10,0,z-6,10,0,z-6,2.24,2.24,twig);
        for (const x of [-8,8]) {
          stick(x,0,z-6,x,0,z-1,1.69,1.69,"#b6cdc7");
          for (const side of [-1,1]) stick(x,0,z-2,x+side*16,side*17,z-6,.65,.65,"#333e42");
        }
      } else {
        stick(-20,-5,0,-20,-5,z-4,3.5,3.1,bark);
        for (const h of [7,15]) stick(-24,-2,h-2,4,3,h,2.1,2.1,"#b87e49");
        if (dust) stick(-24,-2,15,4,3,17,1.65,1.65,snow);
      }
    } else detail(key);
  }
  return Object.freeze({draw});
})();

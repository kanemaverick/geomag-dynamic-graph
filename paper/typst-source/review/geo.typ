#import "design.typ": *
#import "plotstyle.typ": *
#let land=json("plots/land.geojson")
#let continent(x,y,w,landcolor:rgb("#e4ebee"),coast:rgb("#bacbd1"))={
  let pr(u1,u2)=(x+(u1+180)*w/360,y+(90 - u2)*w/360)
  for obj in land.features {
    for (i,ring) in obj.geometry.coordinates.enumerate() {
      let pts=ring.map(p=>pr(..p)).map(p=>(p.at(0)*u,p.at(1)*u))
      at(0,0,polygon(..pts,fill:if i==0 {landcolor} else {white},stroke:0.22pt+coast))
    }
  }
}

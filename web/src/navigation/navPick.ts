import { Raycaster, Vector2, type Intersection, type Object3D, type PerspectiveCamera } from "three";

export type NavInfoPick = {
  kind: string;
  id: string;
  layer?: number;
  stage?: number;
  ownerId?: string;
  rows?:number; cols?:number; center?:[number,number,number]; width?:number; height?:number; count?:number;
};

export type NavHitDetail = {
  id: string;
  kind: string;
  layer?: number;
  stage?: number;
  ownerId?: string;
  address: string;
  point: [number, number, number];
  distance: number;
  instanceId: number | null;
};

export type NavPickResult =
  | { status: "not_performed"; reason: string }
  | { status: "no_hit"; alternates: NavHitDetail[] }
  | { status: "hit"; primary: NavHitDetail; alternates: NavHitDetail[] };

const raycaster = new Raycaster();
const pointer = new Vector2();

function findNav(object: Object3D | null): { info: NavInfoPick; object: Object3D } | null {
  let cur: Object3D | null = object;
  while (cur) {
    const info = cur.userData?.gcNav as NavInfoPick | undefined;
    if (info?.kind) return { info, object: cur };
    cur = cur.parent;
  }
  return null;
}

function toHit(hit: Intersection, info: NavInfoPick): NavHitDetail {
  const inst = hit.instanceId;
  return {
    id: info.id,
    kind: info.kind,
    layer: info.layer,
    stage: info.stage,
    ownerId: info.ownerId,
    address: info.id,
    point: [hit.point.x, hit.point.y, hit.point.z],
    distance: hit.distance,
    instanceId: typeof inst === "number" && inst >= 0 ? inst : null,
  };
}

// Both recorder and controller use the active representation. Muted panels,
// text, routes and the departing view are never navigation targets.
function intersections(scene:Object3D,camera:PerspectiveCamera){
  const root=scene.getObjectByName("nav-operation")??scene.getObjectByName("nav-tensor")??scene;
  const targets:Object3D[]=[];
  root.traverseVisible(obj=>{if(obj.userData.gcNav)targets.push(obj);});
  scene.updateMatrixWorld();
  camera.updateMatrixWorld();
  raycaster.setFromCamera(pointer,camera);
  return raycaster.intersectObjects(targets,false);
}

export function pickNavHits(
  camera: PerspectiveCamera,
  scene: Object3D,
  el: HTMLCanvasElement,
  clientX: number,
  clientY: number,
  maxAlternates = 5,
): NavPickResult {
  const rect = el.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return { status: "no_hit", alternates: [] };
  pointer.x = ((clientX - rect.left) / rect.width) * 2 - 1;
  pointer.y = -((clientY - rect.top) / rect.height) * 2 + 1;
  const hits=intersections(scene,camera);
  const navHits: NavHitDetail[] = [];
  for (const hit of hits) {
    const nav = findNav(hit.object);
    if (!nav) continue;
    const detail = toHit(hit, nav.info);
    if (!navHits.some((h) => h.id === detail.id && h.instanceId === detail.instanceId)) {
      navHits.push(detail);
    }
    if (navHits.length >= maxAlternates) break;
  }
  if (!navHits.length) return { status: "no_hit", alternates: [] };
  return { status: "hit", primary: navHits[0]!, alternates: navHits.slice(1) };
}

/** Navigation — first hit only (behavior unchanged). */
export function pickNavPrimary(
  camera: PerspectiveCamera,
  scene: Object3D,
  el: HTMLCanvasElement,
  clientX: number,
  clientY: number,
): { info: NavInfoPick; object: Object3D; point: import("three").Vector3 } | null {
  const rect = el.getBoundingClientRect();
  pointer.x = ((clientX - rect.left) / rect.width) * 2 - 1;
  pointer.y = -((clientY - rect.top) / rect.height) * 2 + 1;
  const hits=intersections(scene,camera);
  for (const hit of hits) {
    const nav = findNav(hit.object);
    if (nav) return { ...nav, point: hit.point.clone() };
  }
  return null;
}
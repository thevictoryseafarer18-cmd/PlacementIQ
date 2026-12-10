import type {Profile} from './store';
export function estimateOrb(p:Profile){return Math.min(.9,Math.max(.12,.28+(p.cgpa-5)*.075+p.internships*.045+p.projects*.012-p.backlogs*.045+(p.coding_score-50)*.002));}
export function percentDelta(delta:number){return `${delta>=0?'+':''}${Math.round(delta*100)} pts`;}

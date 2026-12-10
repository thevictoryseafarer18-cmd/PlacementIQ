import type {Profile} from './store';
export type Factor={feature:string;contribution:number;direction:'positive'|'negative'|'neutral'};
export type Prediction={probability:number;label:string;confidence_band:string;top_factors:Factor[];model_version:string};
export async function predict(profile:Profile):Promise<Prediction>{const r=await fetch('/api/v1/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(profile)});if(!r.ok)throw new Error('Prediction request failed');return r.json();}
export async function whatif(profile:Profile,feature:string,value:number){const r=await fetch('/api/v1/whatif',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({profile,feature,value})});if(!r.ok)throw new Error('Simulation unavailable');return r.json() as Promise<{baseline_prob:number;new_prob:number;delta:number}>;}

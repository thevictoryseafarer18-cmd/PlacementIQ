import {create} from 'zustand';
export type Profile={cgpa:number;internships:number;projects:number;backlogs:number;coding_score:number;communication_score:number;certifications:number;branch:string;gender:string;workex:string;specialisation:string};
type Store={profile:Profile;set:(key:keyof Profile,value:number|string)=>void;theme:boolean;toggleTheme:()=>void};
export const useStore=create<Store>((set)=>({profile:{cgpa:7.4,internships:1,projects:3,backlogs:0,coding_score:72,communication_score:70,certifications:2,branch:'CS',gender:'Unknown',workex:'No',specialisation:'Finance'},set:(key,value)=>set(s=>({profile:{...s.profile,[key]:value}})),theme:false,toggleTheme:()=>set(s=>({theme:!s.theme}))}));

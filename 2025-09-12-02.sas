/* ================================================================
   Auto Confounder Pipeline (PATCHED)
   - Fix: MINIMAL_SET 미정의, ParameterEstimates 미생성 문제
   - 안전한 SQL IN, Beta=0 보호, 전역 매크로 초기화
   - LINEAR (GLM/REG) / POISSON (GENMOD) 지원
   ================================================================ */

options nodate nonumber mprint mlogic symbolgen;
ods graphics on;

/* ---------------- USER PARAMETERS ---------------- */
%let in_csv       = C:\Users\muhan\Desktop\대학원\말라리아with교수님\말라리아\Total.csv;
%let out_xlsx     = C:\Users\muhan\Desktop\대학원\말라리아with교수님\말라리아\malaria_auto_models.xlsx;
%let out_pdf      = C:\Users\muhan\Desktop\대학원\말라리아with교수님\말라리아\malaria_auto_models.pdf;
%let out_figs     = C:\Users\muhan\Desktop\대학원\말라리아with교수님\말라리아\malaria_figs;

%let outcome      = New_num_sqrt;
%let model_family = LINEAR;      /* LINEAR | POISSON */
%let offset_var   = ;

%let exposures    = hos_dis_km built_dis_mean nightlight_mean culti_dis_mean;
%let base_covars  = Age_at_baseline sex_cat;
%let cand_conf    = Altitude_num temp_mean ch_total_marmay_mean water_dis poverty_08 Density;

%let cie_threshold = 10;
%let sensitivity_drop = ;
%let corr_extra = ;
%let PFMT = pvalue6.3;

/* ------------- GLOBAL INITIALIZATION (PATCH) ------------- */
%global MINIMAL_SET RemainingAfterMinimal FullSet;
%let MINIMAL_SET=;
%let RemainingAfterMinimal=;
%let FullSet=;

/* ---------------- BASIC CHECK ---------------- */
%macro assert_file_exists(path);
  %if %sysfunc(fileexist(&path))=0 %then %do;
     %put ERROR: 파일 없음: &path;
     %abort cancel;
  %end;
%mend;
%assert_file_exists(&in_csv);

/* 1) Import */
proc import datafile="&in_csv" out=work._raw dbms=csv replace;
  guessingrows=max;
run;

/* 2) Preprocess */
data work.analysis;
  set work._raw;
  length sex_cat $6;
  if vtype(sex)='C' then do;
    select (upcase(strip(sex)));
      when ('1','M','MALE','남','남자') sex_cat='Male';
      when ('2','F','FEMALE','여','여자') sex_cat='Female';
      otherwise sex_cat='';
    end;
  end;
  else do;
    if sex=1 then sex_cat='Male';
    else if sex=2 then sex_cat='Female';
    else sex_cat='';
  end;
  if missing(&outcome) then delete;
run;

/* CONTENTS (디버깅용, 필요하면 주석 해제)
proc contents data=work.analysis; run;
*/

/* -------- Helpers: 존재 / 0-분산 필터 -------- */
%macro var_exist_filter(list, out=filtered);
  %local i v keep;
  %let keep=;
  %do i=1 %to %sysfunc(countw(&list));
     %let v=%scan(&list,&i);
     %if %sysfunc(varnum(%sysfunc(open(work.analysis)), &v)) > 0 %then
         %let keep=&keep &v;
     %else %put WARNING: 변수 &v 미존재 → 제외;
  %end;
  %global &out; %let &out=%sysfunc(compbl(&keep));
%mend;

%var_exist_filter(&exposures, out=exposures);
%var_exist_filter(&base_covars, out=base_covars);
%var_exist_filter(&cand_conf, out=cand_conf);

%macro drop_zero_variance(list, out=filtered);
  %local keep i v std;
  %let keep=;
  %if %length(&list)=0 %then %do; %global &out; %let &out=; %return; %end;
  proc means data=work.analysis noprint;
    var &list;
    output out=_varcheck std= / autoname;
  run;
  /* transpose */
  proc transpose data=_varcheck out=_std;
  run;
  data _std2;
    set _std;
    length var $60;
    var=_NAME_;
    std=col1;
    keep var std;
  run;
  %do i=1 %to %sysfunc(countw(&list));
     %let v=%scan(&list,&i);
     %let std=.;
     proc sql noprint; select std into :std from _std2 where upcase(var)=upcase("&v"); quit;
     %if %sysevalf(%superq(std)=,boolean) %then %let std=0;
     %if %sysevalf(&std=0) %then %put WARNING: 변수 &v 표준편차 0 → 제외;
     %else %let keep=&keep &v;
  %end;
  %global &out; %let &out=%sysfunc(compbl(&keep));
%mend;

%drop_zero_variance(&exposures, out=exposures);
%drop_zero_variance(&base_covars, out=base_covars);
%drop_zero_variance(&cand_conf, out=cand_conf);

%put NOTE: exposures=&exposures;
%put NOTE: base_covars=&base_covars;
%put NOTE: cand_conf=&cand_conf;

/* ------------- 안전: 노출/기본 없으면 중단 ------------- */
%if %length(&exposures)=0 %then %do;
  %put ERROR: exposures 비어 있음. 종료.;
  %abort cancel;
%end;
%if %length(&base_covars)=0 %then %put WARNING: base_covars 비어 있음.;

/* ========= 모델 적합 매크로 ========= */
%macro fit_model(dsin=analysis, outpe=param_out, varset=, classvars=sex_cat, label=MODEL);
  %local fam; %let fam=%upcase(&model_family);

  %if %length(%sysfunc(compbl(&varset)))=0 %then %do;
     %put ERROR: fit_model: varset 비어 있음 (label=&label);
     %abort cancel;
  %end;

  %if &fam = LINEAR %then %do;
    /* CLASS 변수 중 실제 존재하는 것만 */
    %local kept_class i cv newclass;
    %let newclass=;
    %do i=1 %to %sysfunc(countw(&classvars));
      %let cv=%scan(&classvars,&i);
      %if %sysfunc(varnum(%sysfunc(open(&dsin)), &cv)) > 0 %then %let newclass=&newclass &cv;
    %end;
    %let newclass=%sysfunc(compbl(&newclass));

    %if %length(&newclass)=0 %then %do;
       proc reg data=&dsin outest=_est_&label noprint;
         model &outcome = &varset;
         ods output ParameterEstimates=&outpe;
       quit;
    %end;
    %else %do;
       proc glm data=&dsin;
         class &newclass;
         model &outcome = &varset / solution;
         ods output ParameterEstimates=&outpe;
       quit;
    %end;
  %end;
  %else %if &fam = POISSON %then %do;
    proc genmod data=&dsin;
      class &classvars;
      model &outcome = &varset / dist=poisson link=log %if %length(&offset_var)%then %do; offset=&offset_var %end;;
      ods output ParameterEstimates=&outpe;
    run; quit;
  %end;

  %if %sysfunc(exist(&outpe))=0 %then %do;
     %put ERROR: ParameterEstimates (&outpe) 미생성 (label=&label). varset=[&varset];
     %abort cancel;
  %end;

  data &outpe;
    set &outpe;
    length EffectName $80 Level $80;
    Parameter_c = coalescec(Parameter,"");
    EffectName = scan(Parameter_c,1,' ');
    if lengthn(Parameter_c) > lengthn(EffectName) then
       Level = substr(Parameter_c, length(EffectName)+2);
    else Level='';
    if upcase(EffectName)='INTERCEPT' then delete;
    Beta = Estimate;
    SE   = StdErr;
    LCL  = Estimate - 1.96*StdErr;
    UCL  = Estimate + 1.96*StdErr;
    length StatStr $60 Pstr $12;
    StatStr = cats(put(Beta,8.3),' (',put(LCL,8.3),', ',put(UCL,8.3),')');
    Pstr   = put(coalesce(Probt, ProbChiSq), &PFMT);
    keep EffectName Level Beta LCL UCL SE StatStr Pstr;
    rename StatStr=&label._Est Pstr=&label._P;
  run;
%mend;

/* -------- SQL IN 리스트 생성 매크로 (PATCH) -------- */
%macro quoted_list(words);
  %local i n out;
  %let out=;
  %let n=%sysfunc(countw(&words));
  %do i=1 %to &n;
    %let out=&out "%upcase(%scan(&words,&i))"%if &i<&n %then ,;
  %end;
  &out
%mend;

/* ===== Change-in-Estimate ===== */
%macro cie_scan;
  %fit_model(varset=%sysfunc(compbl(&exposures &base_covars)), outpe=base_all, label=BASE);

  proc sql;
    create table _base_ref as
    select EffectName, Beta as Beta_base
    from base_all
    where upcase(EffectName) in (%quoted_list(&exposures));
  quit;

  data CIE_Log; length AddedVar $40 Exposure $60 Beta_base Beta_new PctChange 8.; stop; run;

  %let nCand=%sysfunc(countw(&cand_conf));
  %do i=1 %to &nCand;
     %let var=%scan(&cand_conf,&i);
     %fit_model(varset=%sysfunc(compbl(&exposures &base_covars &var)), outpe=tmp_cie, label=TMP);

     proc sql;
       create table _delta as
       select t.EffectName as Exposure length=60,
              b.Beta_base,
              t.Beta as Beta_new,
              "&var" as AddedVar length=40,
              case when abs(b.Beta_base) < 1e-12 then . 
                   else ((t.Beta - b.Beta_base)/b.Beta_base)*100 end as PctChange
       from tmp_cie t
       inner join _base_ref b
         on upcase(t.EffectName)=upcase(b.EffectName);
     quit;
     proc append base=CIE_Log data=_delta force; run;
  %end;

  proc sql;
    create table CIE_Summary as
    select AddedVar,
           mean(abs(PctChange)) as MeanAbsChange,
           max(abs(PctChange))  as MaxAbsChange,
           sum(abs(PctChange) >= &cie_threshold) as CountHits
    from CIE_Log
    group by AddedVar
    order by MaxAbsChange desc;
  quit;
%mend;

/* ===== Forward Minimal Set ===== */
%macro build_minimal_set;
  %fit_model(varset=%sysfunc(compbl(&exposures &base_covars)), outpe=base_ref, label=BASE0);
  proc sql;
    create table _baseline as
    select EffectName, Beta as Beta_ref
    from base_ref
    where upcase(EffectName) in (%quoted_list(&exposures));
  quit;

  %let Remaining=&cand_conf;
  %let MinimalSet=;
  data Minimal_Log; length Iteration 8. AddedVar $40 Exposure $60 Beta_Base Beta_new PctChange 8.; stop; run;
  %let iter=0;

  %do %while(%length(&Remaining) > 0);
     %let iter=%eval(&iter+1);
     %let best_var=;
     %let best_gain=0;
     %let nRem=%sysfunc(countw(&Remaining));

     %do r=1 %to &nRem;
        %let test=%scan(&Remaining,&r);
        %fit_model(varset=%sysfunc(compbl(&exposures &base_covars &MinimalSet &test)), outpe=tmp_sel, label=TMPSEL);

        proc sql;
          create table _chg as
          select t.EffectName as Exposure length=60,
                 b.Beta_ref,
                 t.Beta as Beta_new,
                 "&test" as AddedVar length=40,
                 case when abs(b.Beta_ref) < 1e-12 then .
                      else abs((t.Beta - b.Beta_ref)/b.Beta_ref)*100 end as AbsPct
          from tmp_sel t
          inner join _baseline b
            on upcase(t.EffectName)=upcase(b.EffectName);
        quit;

        proc sql noprint; select sum(AbsPct) into :gain from _chg; quit;
        %if %sysevalf(&gain > &best_gain) %then %do;
           %let best_gain=&gain;
           %let best_var=&test;
           data _best; set _chg; run;
        %end;
     %end;

     %if %sysevalf(&best_gain < &cie_threshold) %then %do;
        %put NOTE: Forward 종료 (best gain=&best_gain < threshold=&cie_threshold).;
        %goto forward_done;
     %end;

     %let MinimalSet=%sysfunc(compbl(&MinimalSet &best_var));

     data _iter;
       set _best;
       Iteration=&iter;
       PctChange=AbsPct;
       Beta_Base=Beta_ref;
       keep Iteration AddedVar Exposure Beta_Base Beta_new PctChange;
     run;
     proc append base=Minimal_Log data=_iter force; run;

     %fit_model(varset=%sysfunc(compbl(&exposures &base_covars &MinimalSet)), outpe=base_ref, label=BASEUP);
     proc sql;
       create table _baseline as
       select EffectName, Beta as Beta_ref
       from base_ref
       where upcase(EffectName) in (%quoted_list(&exposures));
     quit;

     /* Remaining 업데이트 */
     %let temp=;
     %do r=1 %to %sysfunc(countw(&Remaining));
        %let vv=%scan(&Remaining,&r);
        %if %upcase(&vv) ne %upcase(&best_var) %then %let temp=&temp &vv;
     %end;
     %let Remaining=&temp;
  %end;

  %forward_done:
  %global MINIMAL_SET;
  %let MINIMAL_SET=&MinimalSet;
  %put NOTE: MINIMAL_SET 최종 = [&MINIMAL_SET];
%mend;

/* ============== 실행: CIE & Minimal ============== */
%cie_scan;
%build_minimal_set;

%if %length(&MINIMAL_SET)=0 %then %put NOTE: MINIMAL_SET 비어 있음 (어떤 후보도 threshold≥&cie_threshold 변화 X);

/* Remaining & Full */
%macro remaining_conf;
  %local rem i;
  %let rem=;
  %do i=1 %to %sysfunc(countw(&cand_conf));
     %let v=%scan(&cand_conf,&i);
     %if %index(%upcase( &MINIMAL_SET ), %upcase(&v))=0 %then %let rem=&rem &v;
  %end;
  %sysfunc(compbl(&rem))
%mend;
%let RemainingAfterMinimal=%remaining_conf;
%let FullSet=%sysfunc(compbl(&MINIMAL_SET &RemainingAfterMinimal));

%put NOTE: RemainingAfterMinimal = [&RemainingAfterMinimal];
%put NOTE: FullSet = [&FullSet];

/* ===== 모델 블록 ===== */
%macro calc_vif(varlist=, out=VIF_Table);
  %if %upcase(&model_family)=LINEAR %then %do;
    ods output CollinDiag=&out;
    proc reg data=work.analysis;
      model &outcome = &varlist / vif tol collin;
    quit;
  %end;
  %else %do;
    data &out; length Note $60; Note="VIF not for POISSON"; run;
  %end;
%mend;

%macro build_models;
  /* Crude(각 노출) */
  data T2a_all; length RiskFactor $80 Level $80 Model $30 EstStr $60 Pstr $12; stop; run;
  %let nExp=%sysfunc(countw(&exposures));
  %do i=1 %to &nExp;
     %let e=%scan(&exposures,&i);
     %fit_model(varset=%sysfunc(compbl(&e &base_covars)), outpe=crude_&i, label=CRUDE);
     data crude_&i;
       set crude_&i;
       Model="Crude(&e)";
       RiskFactor=EffectName; Level=Level; EstStr=CRUDE_Est; Pstr=CRUDE_P;
       keep Model RiskFactor Level EstStr Pstr;
     run;
     proc append base=T2a_all data=crude_&i force; run;
  %end;

  /* Base */
  %fit_model(varset=%sysfunc(compbl(&exposures &base_covars)), outpe=Base_PE, label=BASE);
  data Base_PE2; set Base_PE;
    Model="Base";
    RiskFactor=EffectName; Level=Level; EstStr=BASE_Est; Pstr=BASE_P;
    keep Model RiskFactor Level EstStr Pstr;
  run;

  /* Minimal */
  %if %length(&MINIMAL_SET) %then %do;
     %fit_model(varset=%sysfunc(compbl(&exposures &base_covars &MINIMAL_SET)), outpe=Mini_PE, label=MINI);
     data Mini_PE2; set Mini_PE;
       Model="Minimal";
       RiskFactor=EffectName; Level=Level; EstStr=MINI_Est; Pstr=MINI_P;
       keep Model RiskFactor Level EstStr Pstr;
     run;
  %end;
  %else %do;
     data Mini_PE2; length Model RiskFactor Level EstStr Pstr $1; stop; run;
  %end;

  /* Full */
  %if %length(&FullSet) %then %do;
     %fit_model(varset=%sysfunc(compbl(&exposures &base_covars &FullSet)), outpe=Full_PE, label=FULL);
     data Full_PE2; set Full_PE;
       Model="Full";
       RiskFactor=EffectName; Level=Level; EstStr=FULL_Est; Pstr=FULL_P;
       keep Model RiskFactor Level EstStr Pstr;
     run;
  %end;
  %else %do;
     data Full_PE2; length Model RiskFactor Level EstStr Pstr $1; stop; run;
  %end;

  /* Sensitivity */
  %if %length(&FullSet)=0 %then %do;
     data Sens_PE2; length Model RiskFactor Level EstStr Pstr $1; stop; run;
  %end;
  %else %do;
     %if %length(&sensitivity_drop)=0 %then %do;
        %calc_vif(varlist=%sysfunc(compbl(&exposures &base_covars &FullSet)), out=VIF_full_diag);
        data _cand;
          set VIF_full_diag;
          Var=Variable;
          if upcase(Var) in (%quoted_list(%sysfunc(compbl(&exposures &base_covars)))) then delete;
        run;
        proc sort data=_cand; by TOL; run;
        data _null_;
          set _cand(obs=1);
          call symputx('sensitivity_drop', Var);
        run;
     %end;
     %put NOTE: Sensitivity drops &sensitivity_drop;
     /* FullSet ? drop */
     %macro drop_one(full, drop);
       %local out i v;
       %let out=;
       %do i=1 %to %sysfunc(countw(&full));
         %let v=%scan(&full,&i);
         %if %upcase(&v) ne %upcase(&drop) %then %let out=&out &v;
       %end;
       &out
     %mend;
     %let SensSet=%drop_one(&FullSet,&sensitivity_drop);
     %fit_model(varset=%sysfunc(compbl(&exposures &base_covars &SensSet)), outpe=Sens_PE, label=SENS);
     data Sens_PE2; set Sens_PE;
       Model="Sensitivity(-&sensitivity_drop)";
       RiskFactor=EffectName; Level=Level; EstStr=SENS_Est; Pstr=SENS_P;
       keep Model RiskFactor Level EstStr Pstr;
     run;
  %end;

  data Table2_all;
    set T2a_all Base_PE2 Mini_PE2 Full_PE2 Sens_PE2;
  run;

  proc sort data=Table2_all; by RiskFactor Level Model; run;
  proc transpose data=Table2_all out=Table2_est prefix=Est_;
    by RiskFactor Level;
    id Model;
    var EstStr;
  run;
  proc transpose data=Table2_all out=Table2_p prefix=P_;
    by RiskFactor Level;
    id Model;
    var Pstr;
  run;
  data Table2_final;
    merge Table2_est Table2_p;
    by RiskFactor Level;
  run;
%mend;

%build_models;

/* VIF (Full) */
%if %length(&FullSet) %then %calc_vif(varlist=%sysfunc(compbl(&exposures &base_covars &FullSet)), out=VIF_Full);
%else %do;
  data VIF_Full; length Note $50; Note="FullSet 없음"; run;
%end;

/* Correlation */
%let corr_vars = %sysfunc(compbl(&exposures &base_covars &MINIMAL_SET &RemainingAfterMinimal &corr_extra));
%if %length(&corr_vars) %then %do;
  proc corr data=work.analysis pearson nosimple outp=corr_raw noprint;
    var &corr_vars;
  run;
  data Corr_Long;
    set corr_raw;
    if _TYPE_='CORR';
    array v {*} &corr_vars;
    length X Y $50;
    do i=1 to dim(v);
      X=_NAME_; Y=vname(v{i}); R=v{i}; output;
    end;
    keep X Y R;
  run;
%end;
%else %do;
  data Corr_Long; length X Y $10 R 8.; stop; run;
%end;

/* Forest Plot (Full 모델에 한해) */
%if %sysfunc(exist(Full_PE)) %then %do;
  data Forest;
    set Full_PE;
    length Term $120;
    Term=cats(EffectName, ifc(Level='','',cats(' (',Level,')')));
  run;
  ods listing gpath="&out_figs";
  ods graphics / imagename="forest_full" imagefmt=png width=7in height=5in;
  proc sgplot data=Forest;
    highlow y=Term low=LCL high=UCL / type=line lineattrs=(thickness=2);
    scatter y=Term x=Beta / markerattrs=(symbol=diamondfilled size=8);
    refline 0 / axis=x lineattrs=(pattern=shortdash);
    xaxis label="Beta (95% CI)";
    yaxis discreteorder=data;
    title "Forest Plot - Full Model";
  run;
%end;

/* Excel */
ods excel file="&out_xlsx" options(embedded_titles='yes');
ods excel options(sheet_name="CIE_Log");     title "CIE Raw Log"; proc print data=CIE_Log noobs; run;
ods excel options(sheet_name="CIE_Summary"); title "CIE Summary"; proc print data=CIE_Summary noobs; run;
ods excel options(sheet_name="Forward_Log"); title "Forward Selection Log"; proc print data=Minimal_Log noobs; run;
ods excel options(sheet_name="Table2");      title "Models"; proc print data=Table2_final noobs; run;
ods excel options(sheet_name="Full_Params"); title "Full Params"; %if %sysfunc(exist(Full_PE)) %then %do; proc print data=Full_PE noobs; run; %end;
ods excel options(sheet_name="VIF_Full");    title "VIF Full"; proc print data=VIF_Full noobs; run;
ods excel options(sheet_name="Correlations");title "Correlations"; proc print data=Corr_Long noobs; run;
ods excel close;

/* PDF */
ods pdf file="&out_pdf" style=journal;
title "CIE Summary (Threshold=&cie_threshold%)"; proc print data=CIE_Summary noobs; run;
title "Forward Selection (MINIMAL_SET=&MINIMAL_SET)"; proc print data=Minimal_Log noobs; run;
title "Model Tables"; proc print data=Table2_final noobs; run;
%if %sysfunc(exist(Forest)) %then %do;
  title "Forest Plot - Full"; 
  proc sgplot data=Forest;
    highlow y=Term low=LCL high=UCL / type=line;
    scatter y=Term x=Beta / markerattrs=(symbol=circlefilled size=7);
    refline 0 / axis=x;
    xaxis label="Beta (95% CI)";
  run;
%end;
title "VIF (Full)"; proc print data=VIF_Full noobs; run;
title "Correlations (first 100)"; proc print data=Corr_Long(obs=100) noobs; run;
ods pdf close;

%put NOTE: MINIMAL_SET = [&MINIMAL_SET];
%put NOTE: FullSet     = [&FullSet];
%put NOTE: Remaining   = [&RemainingAfterMinimal];
%put NOTE: Excel => &out_xlsx;
%put NOTE: PDF   => &out_pdf;

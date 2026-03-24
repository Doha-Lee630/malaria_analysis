/* ================================================================
   Auto Confounder Pipeline (FLEX VERSION)
   - 다중 선택 기준: CIE%, P<alpha, 최소 선택 개수 보장
   - 기존 버전 기반 개선
   ================================================================ */

options nodate nonumber mprint mlogic symbolgen;
ods graphics on;

/* -------- 사용자 설정 -------- */
%let in_csv       = C:\Users\muhan\Desktop\대학원\말라리아with교수님\말라리아\Total.csv;
%let out_xlsx     = C:\Users\muhan\Desktop\대학원\말라리아with교수님\말라리아\malaria_auto_models_flex.xlsx;
%let out_pdf      = C:\Users\muhan\Desktop\대학원\말라리아with교수님\말라리아\malaria_auto_models_flex.pdf;
%let out_figs     = C:\Users\muhan\Desktop\대학원\말라리아with교수님\말라리아\malaria_figs;

%let outcome      = New_num_sqrt;
%let model_family = LINEAR;   /* LINEAR | POISSON */
%let offset_var   = ;

%let exposures    = hos_dis_km built_dis_mean nightlight_mean culti_dis_mean;
%let base_covars  = Age_at_baseline sex_cat;

/* === 후보 교란 (확장) === */
%let cand_conf    = Altitude_num slope_07 temp_mean
                    ch_total_marmay_mean ch_total_octdec_mean
                    water_dis wa_veg_dis_mean sparse_veg_dis_mean
                    ndvi_21_mean MI_21_mean
                    poverty_08 Density UrbanRural pm_25
                    soil_PH soil_Organic_carbon_density;

/* ---- 선택 파라미터 ---- */
%let cie_threshold = 5;      /* CIE 기본 임계 (기존 10→5 완화) */
%let cie_half      = 2.5;    /* 보조 기준: 노출 중 하나라도 ≥ cie_half */
%let p_alpha       = 0.20;   /* P-value 보조 기준 */
%let min_select    = 3;      /* 최소 선택 보장 개수 */
%let max_select    = 12;     /* 안전장치: 너무 많아지지 않도록 (선택 제한) */

%let sensitivity_drop = ;
%let corr_extra = ;
%let PFMT = pvalue6.3;

/* 전역 */
%global MINIMAL_SET RemainingAfterMinimal FullSet;
%let MINIMAL_SET=;
%let RemainingAfterMinimal=;
%let FullSet=;

/* 공용 체크 매크로 */
%macro assert_file_exists(path);
  %if %sysfunc(fileexist(&path))=0 %then %do;
     %put ERROR: 파일 없음: &path;
     %abort cancel;
  %end;
%mend;
%assert_file_exists(&in_csv);

/* ----- Import & Preprocess ----- */
proc import datafile="&in_csv" out=work._raw dbms=csv replace;
  guessingrows=max;
run;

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

/* ---- 변수 존재 & 0분산 필터 ---- */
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
  proc transpose data=_varcheck out=_std;
  run;
  data _std2; set _std; var=_NAME_; std=col1; keep var std; run;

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

%put NOTE: exposures = &exposures;
%put NOTE: base_covars = &base_covars;
%put NOTE: cand_conf = &cand_conf;

%if %length(&exposures)=0 %then %do; %put ERROR: exposures 비어 있음 종료; %abort cancel; %end;

/* ----- 모델 적합 공통 ----- */
%macro fit_model(dsin=analysis, outpe=param_out, varset=, classvars=sex_cat, label=MODEL);
  %local fam newclass i cv;
  %let fam=%upcase(&model_family);
  %if %length(%sysfunc(compbl(&varset)))=0 %then %do;
     %put ERROR: varset 비어 있음 (label=&label);
     %abort cancel;
  %end;

  %if &fam = LINEAR %then %do;
    %let newclass=;
    %do i=1 %to %sysfunc(countw(&classvars));
       %let cv=%scan(&classvars,&i);
       %if %sysfunc(varnum(%sysfunc(open(&dsin)), &cv))>0 %then %let newclass=&newclass &cv;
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
     %put ERROR: ParameterEstimates (&outpe) 실패 (label=&label) varset=[&varset];
     %abort cancel;
  %end;

  data &outpe;
    set &outpe;
    length EffectName $80 Level $80;
    Parameter_c=coalescec(Parameter,"");
    EffectName=scan(Parameter_c,1,' ');
    if lengthn(Parameter_c)>lengthn(EffectName) then Level=substr(Parameter_c,length(EffectName)+2);
    else Level='';
    if upcase(EffectName)='INTERCEPT' then delete;
    Beta=Estimate; SE=StdErr;
    LCL=Estimate - 1.96*StdErr;
    UCL=Estimate + 1.96*StdErr;
    length StatStr $60 Pstr $12;
    StatStr=cats(put(Beta,8.3),' (',put(LCL,8.3),', ',put(UCL,8.3),')');
    Pstr=put(coalesce(Probt, ProbChiSq), &PFMT);
    keep EffectName Level Beta LCL UCL SE StatStr Pstr;
    rename StatStr=&label._Est Pstr=&label._P;
  run;
%mend;

/* 따옴표 리스트 */
%macro quoted_list(words);
  %local i n out;
  %let out=;
  %let n=%sysfunc(countw(&words));
  %do i=1 %to &n;
    %let out=&out "%upcase(%scan(&words,&i))"%if &i<&n %then ,;
  %end;
  &out
%mend;

/* ===== CIE + 보조 P-value 스캔 ===== */
%macro cie_scan;
  %fit_model(varset=%sysfunc(compbl(&exposures &base_covars)), outpe=base_all, label=BASE);

  proc sql;
    create table _base_ref as
    select EffectName, Beta as Beta_base
    from base_all
    where upcase(EffectName) in (%quoted_list(&exposures));
  quit;

  data CIE_Log; length AddedVar $40 Exposure $60 Beta_base Beta_new PctChange Pvalue 8.; stop; run;

  %let nCand=%sysfunc(countw(&cand_conf));
  %do i=1 %to &nCand;
     %let var=%scan(&cand_conf,&i);
     %fit_model(varset=%sysfunc(compbl(&exposures &base_covars &var)), outpe=tmp_cie, label=TMP);

     /* P-value 추출 위해 원본 tmp_cie 사용 */
     proc sql;
       create table _delta as
       select t.EffectName as Exposure length=60,
              b.Beta_base,
              t.Beta as Beta_new,
              "&var" as AddedVar length=40,
              case when abs(b.Beta_base)<1e-12 then .
                   else ((t.Beta - b.Beta_base)/b.Beta_base)*100 end as PctChange,
              coalesce(Probt, ProbChiSq) as Pvalue
       from tmp_cie t
       inner join _base_ref b
         on upcase(t.EffectName)=upcase(b.EffectName);
     quit;
     proc append base=CIE_Log data=_delta force; run;
  %end;

  /* 후보별 요약 (CIE 기준 + P기준 도움) */
  proc sql;
    create table CIE_Summary as
    select AddedVar,
           mean(abs(PctChange)) as MeanAbsChange,
           max(abs(PctChange))  as MaxAbsChange,
           min(Pvalue) as MinPvalue,
           sum(abs(PctChange) >= &cie_threshold) as CountAboveMain,
           sum(abs(PctChange) >= &cie_half) as CountAboveHalf
    from CIE_Log
    group by AddedVar
    order by MaxAbsChange desc;
  quit;
%mend;

/* ===== Forward + 다중 기준 ===== */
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
  data Minimal_Log; length Iteration 8. AddedVar $40 Exposure $60 Beta_Base Beta_new PctChange Reason $25; stop; run;
  %let iter=0;

  %do %while(%length(&Remaining) > 0);
     %if %eval(%sysfunc(countw(&MinimalSet)) >= &max_select) %then %do;
        %put NOTE: 최대 선택 개수(&max_select) 도달 → 중단;
        %goto forward_done;
     %end;

     %let iter=%eval(&iter+1);
     %let best_var=;
     %let best_metric=0;
     %let best_reason=;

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
                 case when abs(b.Beta_ref)<1e-12 then .
                      else ((t.Beta - b.Beta_ref)/b.Beta_ref)*100 end as PctChange,
                 coalesce(Probt, ProbChiSq) as Pvalue
          from tmp_sel t
          inner join _baseline b
            on upcase(t.EffectName)=upcase(b.EffectName);
        quit;

        /* 노출별 변화 집계 */
        proc sql noprint;
          select max(abs(PctChange)), mean(abs(PctChange)), min(Pvalue)
            into :maxC, :meanC, :minP from _chg;
        quit;

        /* 선택 기준 판단 순서:
           1) maxC >= cie_threshold  -> Reason=CIE
           2) (maxC >= cie_half AND minP < &p_alpha) -> Reason=Hybrid
           3) minP < &p_alpha -> Reason=Ponly
        */
        %local reason metric;
        %let reason=;
        %let metric=0;
        %if %sysevalf(&maxC >= &cie_threshold) %then %do; %let reason=CIE; %let metric=&maxC; %end;
        %else %if %sysevalf(&maxC >= &cie_half and &minP < &p_alpha) %then %do; %let reason=Hybrid; %let metric=&maxC; %end;
        %else %if %sysevalf(&minP < &p_alpha) %then %do; %let reason=Ponly; %let metric=%sysevalf( &cie_half - 0.01 ); %end;

        %if %length(&reason) %then %do;
          %if %sysevalf(&metric > &best_metric) %then %do;
             %let best_metric=&metric;
             %let best_var=&test;
             %let best_reason=&reason;
             data _best; set _chg; run;
          %end;
        %end;
     %end;

     /* 한 변수가 선택 자격을 얻었을 때만 채택 */
     %if %length(&best_var)=0 %then %do;
        %put NOTE: Iteration &iter 에서 추가 기준 충족 변수 없음 → forward 중단;
        %goto forward_done;
     %end;

     %let MinimalSet=%sysfunc(compbl(&MinimalSet &best_var));

     data _iter;
       set _best;
       Iteration=&iter;
       PctChange=PctChange;
       Beta_Base=Beta_ref;
       Reason="&best_reason";
       keep Iteration AddedVar Exposure Beta_Base Beta_new PctChange Reason;
     run;
     proc append base=Minimal_Log data=_iter force; run;

     /* baseline 업데이트 */
     %fit_model(varset=%sysfunc(compbl(&exposures &base_covars &MinimalSet)), outpe=base_ref, label=BASEUP);
     proc sql;
       create table _baseline as
       select EffectName, Beta as Beta_ref
       from base_ref
       where upcase(EffectName) in (%quoted_list(&exposures));
     quit;

     /* Remaining에서 제거 */
     %let temp=;
     %do r=1 %to %sysfunc(countw(&Remaining));
        %let vv=%scan(&Remaining,&r);
        %if %upcase(&vv) ne %upcase(&best_var) %then %let temp=&temp &vv;
     %end;
     %let Remaining=&temp;
  %end;

  %forward_done:
  /* 최소 개수 강제 */
  %if %length(&MinimalSet)=0 or %eval(%sysfunc(countw(&MinimalSet)) < &min_select) %then %do;
     %put NOTE: 최소 개수(&min_select) 미달 → CIE_Summary 상위 보충;
     /* CIE_Summary에서 MaxAbsChange 순으로 추가 */
     %local needed;
     %let needed = %eval(&min_select - %sysfunc(countw(&MinimalSet)));
     %if %sysfunc(exist(CIE_Summary)) %then %do;
        data _top;
          set CIE_Summary;
          if indexw(upcase("&MinimalSet"), upcase(AddedVar))=0;
        run;
        proc sort data=_top; by descending MaxAbsChange; run;
        data _add;
          set _top(obs=&needed);
          call symputx(cats('addc_',_n_), AddedVar);
        run;
        %local ai addv;
        %do ai=1 %to &needed;
          %let addv=&&addc_&ai;
          %if %length(&addv) %then %let MinimalSet=%sysfunc(compbl(&MinimalSet &addv));
        %end;
     %end;
  %end;

  %global MINIMAL_SET;
  %let MINIMAL_SET=&MinimalSet;
  %put NOTE: MINIMAL_SET 최종 = [&MINIMAL_SET];
%mend;

/* === 실행: 스캔 & 선택 === */
%cie_scan;
%build_minimal_set;

/* 나머지 / Full */
%macro remaining_conf;
  %local rem i v;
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

/* ----- 이하: 이전 패치와 동일한 모델 구축 (간결 버전) ----- */
/* (생략하고 싶으면 알려줘) ? 여기서는 핵심 표/Forest만 생성 */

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

/* 모델 묶음 */
%macro build_models;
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

  %fit_model(varset=%sysfunc(compbl(&exposures &base_covars)), outpe=Base_PE, label=BASE);
  data Base_PE2; set Base_PE;
    Model="Base"; RiskFactor=EffectName; Level=Level; EstStr=BASE_Est; Pstr=BASE_P;
    keep Model RiskFactor Level EstStr Pstr;
  run;

  %if %length(&MINIMAL_SET) %then %do;
     %fit_model(varset=%sysfunc(compbl(&exposures &base_covars &MINIMAL_SET)), outpe=Mini_PE, label=MINI);
     data Mini_PE2; set Mini_PE;
       Model="Minimal"; RiskFactor=EffectName; Level=Level; EstStr=MINI_Est; Pstr=MINI_P;
       keep Model RiskFactor Level EstStr Pstr;
     run;
  %end; %else %do; data Mini_PE2; length Model RiskFactor Level EstStr Pstr $1; stop; run; %end;

  %if %length(&FullSet) %then %do;
     %fit_model(varset=%sysfunc(compbl(&exposures &base_covars &FullSet)), outpe=Full_PE, label=FULL);
     data Full_PE2; set Full_PE;
       Model="Full"; RiskFactor=EffectName; Level=Level; EstStr=FULL_Est; Pstr=FULL_P;
       keep Model RiskFactor Level EstStr Pstr;
     run;
  %end; %else %do; data Full_PE2; length Model RiskFactor Level EstStr Pstr $1; stop; run; %end;

  /* Sensitivity: Full에서 1개 제거 */
  %if %length(&FullSet) %then %do;
     %if %length(&sensitivity_drop)=0 %then %do;
        %calc_vif(varlist=%sysfunc(compbl(&exposures &base_covars &FullSet)), out=VIF_full_diag);
        data _cand; set VIF_full_diag; Var=Variable;
          if upcase(Var) in (%quoted_list(%sysfunc(compbl(&exposures &base_covars)))) then delete;
        run;
        proc sort data=_cand; by TOL; run;
        data _null_; set _cand(obs=1); call symputx('sensitivity_drop',Var); run;
     %end;
     %macro drop_one(full, drop);
       %local out j t;
       %let out=;
       %do j=1 %to %sysfunc(countw(&full));
         %let t=%scan(&full,&j);
         %if %upcase(&t) ne %upcase(&drop) %then %let out=&out &t;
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
  %end; %else %do; data Sens_PE2; length Model RiskFactor Level EstStr Pstr $1; stop; run; %end;

  data Table2_all;
    set T2a_all Base_PE2 Mini_PE2 Full_PE2 Sens_PE2;
  run;

  proc sort data=Table2_all; by RiskFactor Level Model; run;
  proc transpose data=Table2_all out=Table2_est prefix=Est_;
    by RiskFactor Level; id Model; var EstStr;
  run;
  proc transpose data=Table2_all out=Table2_p prefix=P_;
    by RiskFactor Level; id Model; var Pstr;
  run;
  data Table2_final; merge Table2_est Table2_p; by RiskFactor Level; run;
%mend;

%build_models;

/* VIF & Correlation */
%if %length(&FullSet) %then %calc_vif(varlist=%sysfunc(compbl(&exposures &base_covars &FullSet)), out=VIF_Full);
%else %do; data VIF_Full; length Note $40; Note="FullSet 없음"; run; %end;

%let corr_vars = %sysfunc(compbl(&exposures &base_covars &MINIMAL_SET &RemainingAfterMinimal &corr_extra));
%if %length(&corr_vars) %then %do;
  proc corr data=work.analysis nosimple pearson outp=corr_raw noprint;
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
%end; %else %do; data Corr_Long; length X Y $10 R 8.; stop; run; %end;

/* Forest (Full) */
%if %sysfunc(exist(Full_PE)) %then %do;
  data Forest; set Full_PE; length Term $120; Term=cats(EffectName,ifc(Level='','',cats(' (',Level,')'))); run;
  ods listing gpath="&out_figs";
  ods graphics / imagename="forest_full_flex" imagefmt=png width=7in height=5in;
  proc sgplot data=Forest;
    highlow y=Term low=LCL high=UCL / type=line;
    scatter y=Term x=Beta / markerattrs=(symbol=diamondfilled size=8);
    refline 0 / axis=x lineattrs=(pattern=shortdash);
    xaxis label="Beta (95% CI)";
    yaxis discreteorder=data;
    title "Forest Plot - Full (Flex)";
  run;
%end;

/* Excel */
ods excel file="&out_xlsx" options(embedded_titles='yes');
ods excel options(sheet_name="CIE_Log");     title "CIE Raw Log"; proc print data=CIE_Log noobs; run;
ods excel options(sheet_name="CIE_Summary"); title "CIE Summary"; proc print data=CIE_Summary noobs; run;
ods excel options(sheet_name="Forward_Log"); title "Forward Selection (Reason)"; proc print data=Minimal_Log noobs; run;
ods excel options(sheet_name="Table2");      title "Models"; proc print data=Table2_final noobs; run;
ods excel options(sheet_name="Full_Params"); %if %sysfunc(exist(Full_PE)) %then %do; title "Full Params"; proc print data=Full_PE noobs; run; %end;
ods excel options(sheet_name="VIF_Full");    title "VIF Full"; proc print data=VIF_Full noobs; run;
ods excel options(sheet_name="Correlations");title "Correlations"; proc print data=Corr_Long noobs; run;
ods excel close;

/* PDF */
ods pdf file="&out_pdf" style=journal;
title "CIE Summary"; proc print data=CIE_Summary noobs; run;
title "Forward Selection (MINIMAL_SET=&MINIMAL_SET)"; proc print data=Minimal_Log noobs; run;
title "Model Table"; proc print data=Table2_final noobs; run;
%if %sysfunc(exist(Forest)) %then %do;
  title "Forest - Full"; proc sgplot data=Forest;
    highlow y=Term low=LCL high=UCL / type=line;
    scatter y=Term x=Beta;
    refline 0 / axis=x;
  run; %end;
title "VIF Full"; proc print data=VIF_Full noobs; run;
title "Correlations (first 100)"; proc print data=Corr_Long(obs=100) noobs; run;
ods pdf close;

%put NOTE: MINIMAL_SET = [&MINIMAL_SET];
%put NOTE: FullSet = [&FullSet];
%put NOTE: Remaining = [&RemainingAfterMinimal];
%put NOTE: Excel => &out_xlsx;
%put NOTE: PDF   => &out_pdf;

title "Base model coefficients";
proc print data=base_all; where upcase(EffectName) in (%upcase("HOS_DIS_KM" "BUILT_DIS_MEAN" "NIGHTLIGHT_MEAN" "CULTI_DIS_MEAN")); run;

title "CIE Summary";
proc print data=CIE_Summary; run;

title "Forward selection log";
proc print data=Minimal_Log; run;

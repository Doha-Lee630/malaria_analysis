/* ================================================================
   Auto Confounder Pipeline (DIAGNOSTIC VERSION - REFACTORED)
   - 상세 탈락/선정 이유 테이블 생성
   - 다중 기준: CIE, Hybrid, P, Abs Change, AIC 개선, 최소·TopK 강제
   - 노출 표준화 옵션
   - 강화된 예외/락/빈리스트 방어
   ================================================================ */

options nodate nonumber mprint mlogic symbolgen;
ods graphics on;

/* -------- 사용자 설정 (필요시 수정) -------- */
%let in_csv       = C:\Users\muhan\Desktop\대학원\말라리아with교수님\말라리아\Total.csv;
%let out_xlsx     = C:\Users\muhan\Desktop\대학원\말라리아with교수님\말라리아\malaria_auto_models_diag.xlsx;
%let out_pdf      = C:\Users\muhan\Desktop\대학원\말라리아with교수님\말라리아\malaria_auto_models_diag.pdf;
%let out_figs     = C:\Users\muhan\Desktop\대학원\말라리아with교수님\말라리아\malaria_figs;

%let outcome      = New_num_sqrt;
%let model_family = LINEAR;   /* LINEAR | POISSON */
%let offset_var   = ;

%let exposures    = hos_dis_km built_dis_mean nightlight_mean culti_dis_mean;
%let base_covars  = Age_at_baseline sex_cat;

%let cand_conf    = Altitude_num slope_07 temp_mean
                    ch_total_marmay_mean ch_total_octdec_mean
                    water_dis wa_veg_dis_mean sparse_veg_dis_mean
                    ndvi_21_mean MI_21_mean
                    poverty_08 Density UrbanRural pm_25
                    soil_PH soil_Organic_carbon_density;

/* 선택 규칙 파라미터 */
%let cie_threshold = 5;
%let cie_half      = 2.5;
%let p_alpha       = 0.20;
%let abs_threshold = 0.02;
%let small_beta_cutoff = 0.01;
%let aic_select    = YES;     /* YES/NO */
%let aic_delta     = -2;      /* (음수) */
%let min_select    = 3;
%let top_k_force   = 3;
%let max_select    = 15;
%let standardize_exposures = YES;

/* 기타 */
%let sensitivity_drop = ;
%let corr_extra = ;
%let PFMT = pvalue6.3;

%global MINIMAL_SET RemainingAfterMinimal FullSet BaseAIC;
%let MINIMAL_SET=; %let RemainingAfterMinimal=; %let FullSet=; %let BaseAIC=.;

/* ========== 1. Import & Preprocess ========== */
%macro assert_file_exists(path);
  %if %sysfunc(fileexist(&path))=0 %then %do;
     %put ERROR: 파일 없음: &path;
     %abort cancel;
  %end;
%mend;
%assert_file_exists(&in_csv);

proc import datafile="&in_csv" out=work._raw dbms=csv replace; guessingrows=max; run;

data work.analysis_raw;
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

/* ===== 표준화 매크로 (락 회피 간단형) ===== */
%macro maybe_standardize(in=analysis_raw, out=analysis, exposures=, standardize=YES);
  %if %sysfunc(exist(&in))=0 %then %do;
     %put ERROR: maybe_standardize: &in 없음;
     %return;
  %end;
  %let exp_clean=;
  %let dsid=%sysfunc(open(&in,i));
  %if &dsid=0 %then %do;
     %put ERROR: maybe_standardize: &in open 실패;
     %return;
  %end;
  %do i=1 %to %sysfunc(countw(&exposures,%str( )));
     %let v=%scan(&exposures,&i,%str( ));
     %if %sysfunc(varnum(&dsid,&v))>0 %then %let exp_clean=&exp_clean &v;
     %else %put WARNING: maybe_standardize: 노출 변수 &v 미존재 → 제외;
  %end;
  %let rc=%sysfunc(close(&dsid));
  %let exp_clean=%sysfunc(compbl(&exp_clean));

  %if %upcase(&standardize)=YES and %length(&exp_clean) %then %do;
     proc stdize data=&in out=&out method=std;
       var &exp_clean;
     run;
     /* 비표준화 다른 변수 merge */
     data &out;
       merge &out &in(keep=%sysfunc(compbl(&base_covars &cand_conf &offset_var)) );
     run;
     %put NOTE: 표준화 완료 (변수=&exp_clean).;
  %end;
  %else %do;
     data &out; set &in; run;
     %put NOTE: 표준화 스킵 또는 유효 노출 없음.;
  %end;
%mend;
%maybe_standardize(in=analysis_raw, out=analysis, exposures=&exposures, standardize=&standardize_exposures);

/* 존재 필터 */
%macro var_exist_filter(list, out=filtered, ds=analysis);
  %local dsid keep i v;
  %let list=%sysfunc(compbl(&list));
  %if %length(%superq(list))=0 %then %do; %global &out; %let &out=; %return; %end;
  %if %sysfunc(exist(&ds))=0 %then %do; %put ERROR: var_exist_filter: &ds 없음; %global &out; %let &out=; %return; %end;
  %let dsid=%sysfunc(open(&ds,i));
  %if &dsid=0 %then %do; %put ERROR: var_exist_filter: &ds open 실패; %global &out; %let &out=; %return; %end;
  %let keep=;
  %do i=1 %to %sysfunc(countw(&list,%str( )));
     %let v=%scan(&list,&i,%str( ));
     %if %sysfunc(varnum(&dsid,&v))>0 %then %let keep=&keep &v;
     %else %put WARNING: var_exist_filter: 변수 &v 미존재 → 제외;
  %end;
  %let rc=%sysfunc(close(&dsid));
  %let keep=%sysfunc(compbl(&keep));
  %global &out; %let &out=&keep;
  %put NOTE: var_exist_filter 결과 &out=<&&&out>;
%mend;
%var_exist_filter(&exposures,  out=exposures);
%var_exist_filter(&base_covars,out=base_covars);
%var_exist_filter(&cand_conf,  out=cand_conf);

/* Zero variance robust */
/* 안정판: zero variance + 문자형 단일 레벨 제거 */
%macro drop_zero_variance_safe(
    list,
    out=filtered,
    ds=analysis,
    keep_level1=NO,
    trim_blank=YES
);
  %local cleaned n dsid num_list char_list i v vnum vtype rc final_keep
         has_num has_char this_std this_nlev kept;

  %let cleaned=%sysfunc(compbl(&list));
  %if %length(%superq(cleaned))=0 %then %do;
     %global &out; %let &out=;
     %put NOTE: drop_zero_variance_safe(&out): 입력 리스트 비어 있음 → 빈 반환;
     %return;
  %end;

  %if %sysfunc(exist(&ds))=0 %then %do;
     %put ERROR: drop_zero_variance_safe: 데이터셋 &ds 없음;
     %global &out; %let &out=;
     %return;
  %end;

  %let dsid=%sysfunc(open(&ds,i));
  %if &dsid=0 %then %do;
     %put ERROR: drop_zero_variANCE_safe: &ds open 실패 SYSMSG=%sysfunc(sysmsg());
     %global &out; %let &out=;
     %return;
  %end;

  %let num_list=;
  %let char_list=;
  %let n=%sysfunc(countw(&cleaned,%str( )));

  /* 변수 유형 분류 */
  %do i=1 %to &n;
     %let v=%scan(&cleaned,&i,%str( ));
     %let vnum=%sysfunc(varnum(&dsid,&v));
     %if &vnum=0 %then %do;
        %put WARNING: dzv: 변수 &v 미존재 → 제외;
        %goto nextvar;
     %end;
     %let vtype=%sysfunc(vartype(&dsid,&vnum));
     %if &vtype = N %then %let num_list=&num_list &v;
     %else %if &vtype = C %then %let char_list=&char_list &v;
     %else %put WARNING: dzv: 변수 &v 유형 &vtype 알 수 없음 → 무시;
     %nextvar:
  %end;

  %let rc=%sysfunc(close(&dsid));

  %if %length(%superq(num_list)) %then %let num_list=%sysfunc(compbl(&num_list));
  %if %length(%superq(char_list)) %then %let char_list=%sysfunc(compbl(&char_list));

  %let has_num = %sysevalf(%length(%superq(num_list))>0);
  %let has_char= %sysevalf(%length(%superq(char_list))>0);

  /* 숫자형: 표준편차 */
  %if &has_num %then %do;
     proc means data=&ds noprint;
       var &num_list;
       output out=_dzv_num_stats std=/autoname;
     run;

     proc transpose data=_dzv_num_stats out=_dzv_num_t; run;

     data _dzv_num_long;
       set _dzv_num_t;
       length var $32;
       var=_NAME_;
       std=col1;
       keep var std;
     run;
  %end;
  %else %do;
     /* 빈 숫자 결과 데이터셋 (문제 있었던 위치 교정) */
     data _dzv_num_long;
       length var $32 std 8.;
       stop;
     run;
  %end;

  /* 문자형: 레벨 수 */
  %if &has_char %then %do;
     %local sel_list; %let sel_list=;
     %do i=1 %to %sysfunc(countw(&char_list,%str( )));
        %let v=%scan(&char_list,&i,%str( ));
        %if &i>1 %then %let sel_list=&sel_list,;
        %if %upcase(&trim_blank)=YES %then
          %let sel_list=&sel_list count(distinct case when strip(&v) ne '' then &v end) as nlev_&v;
        %else
          %let sel_list=&sel_list count(distinct &v) as nlev_&v;
     %end;

     proc sql noprint;
       create table _dzv_char as
       select &sel_list from &ds;
     quit;

     data _dzv_char_long;
       set _dzv_char;
       array nlevs {*} _numeric_;
       do _i=1 to dim(nlevs);
          length var $32;
          var = scan(vname(nlevs[_i]),2,'_');  /* nlev_<var> */
          nlevels = nlevs[_i];
          output;
       end;
       keep var nlevels;
     run;
  %end;
  %else %do;
     /* 빈 문자형 결과 데이터셋 (문제 있었던 위치 교정) */
     data _dzv_char_long;
       length var $32 nlevels 8.;
       stop;
     run;
  %end;

  /* 유지/제거 판정 */
  %let final_keep=;
  %do i=1 %to &n;
     %let v=%scan(&cleaned,&i,%str( ));
     %let kept=1;

     /* 숫자형 */
     %if &has_num and %sysfunc(indexw(&num_list,&v)) %then %do;
        %local this_std;
        %let this_std=.;
        proc sql noprint; select std into :this_std from _dzv_num_long where upcase(var)=upcase("&v"); quit;
        %if %sysevalf(%superq(this_std)=,boolean) %then %let this_std=0;
        %if %sysevalf(&this_std=0) %then %do;
           %put WARNING: dzv: 숫자형 &v 표준편차 0 → 제거;
           %let kept=0;
        %end;
     %end;
     /* 문자형 */
     %else %if &has_char and %sysfunc(indexw(&char_list,&v)) %then %do;
        %local this_nlev;
        %let this_nlev=0;
        proc sql noprint; select nlevels into :this_nlev from _dzv_char_long where upcase(var)=upcase("&v"); quit;
        %if %sysevalf(%superq(this_nlev)=,boolean) %then %let this_nlev=0;
        %if %sysevalf(&this_nlev<=1) %then %do;
           %if %upcase(&keep_level1)=YES %then
             %put NOTE: dzv: 문자형 &v 레벨 &this_nlev (≤1) 유지(keep_level1=YES);
           %else %do;
             %put WARNING: dzv: 문자형 &v 레벨 &this_nlev (≤1) → 제거;
             %let kept=0;
           %end;
        %end;
     %end;

     %if &kept %then %let final_keep=&final_keep &v;
  %end;

  %let final_keep=%sysfunc(compbl(&final_keep));
  %global &out; %let &out=&final_keep;
  %put NOTE: drop_zero_variance_safe 결과 &out=<&&&out>;
%mend;
%macro drop_zero_variance(list, out=filtered, ds=analysis); %drop_zero_variance_safe(&list,out=&out,ds=&ds); %mend;

%drop_zero_variance(&exposures,  out=exposures);
%drop_zero_variance(&base_covars,out=base_covars);
%drop_zero_variance(&cand_conf,  out=cand_conf);

%if %length(&exposures)=0 %then %do; %put ERROR: exposures 비어 있음; %abort cancel; %end;

/* ========== 2. 모델 적합 공통 ========== */
%macro fit_model(
    dsin=analysis,
    outpe=param_out,
    varset=,
    classvars=sex_cat,
    label=MODEL,
    wantAIC=NO
);
  %local fam newclass i cv _AIC _AICC _BIC;
  %let fam=%upcase(&model_family);
  %let _AIC=.; %let _AICC=.; %let _BIC=.;

  %if %length(%sysfunc(compbl(&varset)))=0 %then %do;
     %put ERROR: varset 비어 있음 (label=&label);
     %abort cancel;
  %end;

  %if &fam=LINEAR %then %do;
    %let newclass=;
    %do i=1 %to %sysfunc(countw(&classvars));
      %let cv=%scan(&classvars,&i);
      %if %sysfunc(varnum(%sysfunc(open(&dsin)),&cv))>0 %then %let newclass=&newclass &cv;
    %end;
    %let newclass=%sysfunc(compbl(&newclass));

    ods output ParameterEstimates=_pe_&label FitStatistics=_fit_&label;
    proc glmselect data=&dsin;
      %if %length(&newclass) %then %do; class &newclass; %end;
      model &outcome = &varset / selection=none stats=all;
    quit;

    %if %upcase(&wantAIC)=YES and %sysfunc(exist(_fit_&label)) %then %do;
      proc contents data=_fit_&label noprint out=_fitvars_&label(keep=name); run;
      %local hasAIC hasAICC hasSBC hasCriterion hasValue;
      %let hasAIC=0; %let hasAICC=0; %let hasSBC=0; %let hasCriterion=0; %let hasValue=0;
      data _null_;
        set _fitvars_&label;
        select(upcase(name));
          when('AIC')  call symputx('hasAIC',1);
          when('AICC') call symputx('hasAICC',1);
          when('SBC','BIC') call symputx('hasSBC',1);
          when('CRITERION') call symputx('hasCriterion',1);
          when('VALUE') call symputx('hasValue',1);
          otherwise;
        end;
      run;
      %if (&hasAIC or &hasAICC or &hasSBC) %then %do; /* Wide */
        data _aic_&label;
          set _fit_&label;
          length Model $20; Model="&label";
          AIC  = %sysfunc(ifc(&hasAIC, AIC, .));
          AICc = %sysfunc(ifc(&hasAICC, AICC, .));
          BIC  = .;
          %if &hasSBC %then %do; if missing(BIC) then BIC=SBC; %end;
        run;
        proc sql noprint;
          %if &hasAIC %then %do; select AIC into :_AIC from _aic_&label; %end;
          %if &hasAICC %then %do; select AICc into :_AICC from _aic_&label; %end;
          %if &hasSBC %then %do; select BIC into :_BIC from _aic_&label; %end;
        quit;
        %put NOTE: (&label) FitStats Wide → AIC=&_AIC AICc=&_AICC BIC=&_BIC;
      %end;
      %else %if (&hasCriterion and &hasValue) %then %do; /* Long */
        proc sql noprint;
          create table _aic_&label as
          select "&label" as Model length=20,
                 max(case when upcase(Criterion)='AIC'  then Value end) as AIC,
                 max(case when upcase(Criterion)='AICC' then Value end) as AICc,
                 max(case when upcase(Criterion) in ('SBC','BIC') then Value end) as BIC
          from _fit_&label;
          select AIC into :_AIC from _aic_&label;
          select AICc into :_AICC from _aic_&label;
          select BIC into :_BIC from _aic_&label;
        quit;
        %put NOTE: (&label) FitStats Long → AIC=&_AIC AICc=&_AICC BIC=&_BIC;
      %end;
      %else %put WARNING: (&label) FitStatistics 구조 인식 실패 → AIC 생략;
    %end;

    %if %sysfunc(exist(_pe_&label))=0 %then %do;
       %put ERROR: (&label) ParameterEstimates 생성 실패;
       %abort cancel;
    %end;
    data &outpe;
      set _pe_&label;
      where upcase(Parameter) ne 'INTERCEPT';
      length EffectName $80 Level $80;
      EffectName=Parameter;
      Level=ClassVal0;
      Beta=Estimate; SE=StdErr;
      LCL=LowerCL; UCL=UpperCL;
      length StatStr $60 Pstr $12;
      StatStr=cats(put(Beta,8.3),' (',put(LCL,8.3),', ',put(UCL,8.3),')');
      Pstr=put(ProbF,&PFMT);
      keep EffectName Level Beta LCL UCL SE StatStr Pstr;
    run;
  %end;
  %else %if &fam=POISSON %then %do;
    ods output ParameterEstimates=_pe_&label FitStatistics=_fit_&label;
    proc genmod data=&dsin;
      class &classvars;
      model &outcome = &varset / dist=poisson link=log %if %length(&offset_var) %then offset=&offset_var;;
    run; quit;
    %if %upcase(&wantAIC)=YES and %sysfunc(exist(_fit_&label)) %then %do;
      proc sql noprint;
        select Value into :_AIC from _fit_&label where upcase(Criterion)='AIC';
      quit;
      data _aic_&label; length Model $20; Model="&label"; AIC=&_AIC; run;
      %put NOTE: (&label) Poisson AIC=&_AIC;
    %end;
    data &outpe;
      set _pe_&label;
      where upcase(Parameter) ne 'INTERCEPT';
      length EffectName $80 Level $80;
      EffectName=Parameter; Level=ClassVal0;
      Beta=Estimate; SE=StdErr;
      LCL=LowerWaldCL; UCL=UpperWaldCL;
      length StatStr $60 Pstr $12;
      StatStr=cats(put(Beta,8.3),' (',put(LCL,8.3),', ',put(UCL,8.3),')');
      Pstr=put(ProbChiSq,&PFMT);
      keep EffectName Level Beta LCL UCL SE StatStr Pstr;
    run;
  %end;
  %else %do;
    %put ERROR: model_family=&model_family 지원 안함;
    %abort cancel;
  %end;
%mend;

/* 따옴표 리스트 */
%macro qlist(list);
  %local cleaned n i token out;
  %let cleaned=%sysfunc(compbl(&list));
  %if %length(&cleaned)=0 %then %do; "___NO_VAR___" %return; %end;
  %let n=%sysfunc(countw(&cleaned,%str( )));
  %let out=;
  %do i=1 %to &n;
     %let token=%upcase(%scan(&cleaned,&i,%str( )));
     %if &i=1 %then %let out="%superq(token)";
     %else %let out=&out,"%superq(token)";
  %end;
  &out
%mend;

/* ========== 3. CIE + P + ABS + AIC 스캔 ========== */
%macro scan_candidates;
  %fit_model(varset=%sysfunc(compbl(&exposures &base_covars)), outpe=base_all, label=BASE, wantAIC=YES);

  %if %sysfunc(exist(_aic_BASE)) %then %do;
     proc sql noprint; select coalesce(AIC_calc, AIC) into :BaseAIC from _aic_BASE; quit;
     %put NOTE: Base AIC = &BaseAIC;
  %end;
  %if %sysevalf(%superq(BaseAIC)=,boolean) %then %let BaseAIC=.;

  proc sql;
    create table _base_ref as
    select EffectName, Beta as Beta_base
    from base_all
    where upcase(EffectName) in (%qlist(&exposures));
  quit;

  data CIE_Log;
    length AddedVar $40 Exposure $60 Beta_base Beta_new PctChange AbsChange Pvalue AIC DeltaAIC 8.;
    stop;
  run;

  %let nCand=%sysfunc(countw(&cand_conf));
  %do i=1 %to &nCand;
     %let var=%scan(&cand_conf,&i);

     %fit_model(
       varset=%sysfunc(compbl(&exposures &base_covars &var)),
       outpe=tmp_cie,
       label=TMP&i,
       wantAIC=YES
     );

     %local currAIC DeltaAIC;
     %let currAIC=.;
     %if %sysfunc(exist(_aic_TMP&i)) %then %do;
        proc sql noprint; select coalesce(AIC_calc, AIC) into :currAIC from _aic_TMP&i; quit;
     %end;

     %let DeltaAIC=.;
     %if %upcase(&aic_select)=YES and %sysevalf(&currAIC ne .) and %sysevalf(&BaseAIC ne .) %then
        %let DeltaAIC=%sysevalf(&currAIC - &BaseAIC);

     proc sql;
       create table _delta as
       select t.EffectName as Exposure length=60,
              b.Beta_base,
              t.Beta as Beta_new,
              "&var" as AddedVar length=40,
              case when abs(b.Beta_base)<&small_beta_cutoff then ((t.Beta - b.Beta_base)/&small_beta_cutoff)*100
                   else ((t.Beta - b.Beta_base)/b.Beta_base)*100 end as PctChange,
              (t.Beta - b.Beta_base) as AbsChange,
              coalesce(t.Probt, t.ProbChiSq, t.ProbF) as Pvalue,
              %if %upcase(&aic_select)=YES %then &currAIC; %else .; as AIC,
              %if %upcase(&aic_select)=YES %then &DeltaAIC; %else .; as DeltaAIC
       from tmp_cie t
       inner join _base_ref b
         on upcase(t.EffectName)=upcase(b.EffectName);
     quit;

     proc append base=CIE_Log data=_delta force; run;
  %end;

  /* 집계 */
  proc sql;
    create table CIE_Summary as
    select AddedVar,
           mean(abs(PctChange)) as MeanAbsChange,
           max(abs(PctChange))  as MaxAbsChange,
           mean(abs(AbsChange)) as MeanAbsDiff,
           max(abs(AbsChange))  as MaxAbsDiff,
           min(Pvalue)          as MinPvalue,
           min(DeltaAIC)        as BestDeltaAIC,
           sum(abs(PctChange) >= &cie_threshold) as CountAboveMain,
           sum(abs(PctChange) >= &cie_half)      as CountAboveHalf,
           sum(abs(AbsChange) >= &abs_threshold) as CountAbsMet
    from CIE_Log
    group by AddedVar
    order by MaxAbsChange desc;
  quit;
%mend;
%scan_candidates;

/* ========== 4. Forward Selection + 사유 로깅 ========== */
%macro forward_select;
  %fit_model(varset=%sysfunc(compbl(&exposures &base_covars)), outpe=base_ref, label=BASE0, wantAIC=YES);
  proc sql;
    create table _baseline as
    select EffectName, Beta as Beta_ref
    from base_ref
    where upcase(EffectName) in (%qlist(&exposures));
  quit;

  %global MINIMAL_SET;
  %let MINIMAL_SET=;
  %let Remaining=&cand_conf;

  data Minimal_Log;
    length Iteration 8. AddedVar $40 Exposure $60 Beta_Base Beta_New PctChange AbsChange Pvalue DeltaAIC Reason $20;
    stop;
  run;

  %let iter=0;
  %do %while(%length(&Remaining) > 0);
     %if %eval(%sysfunc(countw(&MINIMAL_SET)) >= &max_select) %then %do;
        %put NOTE: 최대 선택(&max_select) 도달 → 중단;
        %goto after_forward;
     %end;

     %let iter=%eval(&iter+1);
     %let best_var=;
     %let best_score=-1;
     %let nRem=%sysfunc(countw(&Remaining));

     %do r=1 %to &nRem;
        %let test=%scan(&Remaining,&r);
        %fit_model(varset=%sysfunc(compbl(&exposures &base_covars &MINIMAL_SET &test)),
                   outpe=tmp_sel, label=FWD&r, wantAIC=YES);

        proc sql;
          create table _chg as
          select t.EffectName as Exposure length=60,
                 b.Beta_ref,
                 t.Beta as Beta_new,
                 "&test" as AddedVar length=40,
                 case when abs(b.Beta_ref)<&small_beta_cutoff then ((t.Beta - b.Beta_ref)/&small_beta_cutoff)*100
                      else ((t.Beta - b.Beta_ref)/b.Beta_ref)*100 end as PctChange,
                 (t.Beta - b.Beta_ref) as AbsChange,
                 coalesce(t.Probt, t.ProbChiSq, t.ProbF) as Pvalue
          from tmp_sel t
          inner join _baseline b
            on upcase(t.EffectName)=upcase(b.EffectName);
        quit;

        proc sql noprint;
          select max(abs(PctChange)), max(abs(AbsChange)), min(Pvalue)
            into :mxC, :mxAbs, :minP from _chg;
        quit;

        %local currAIC deltaAIC;
        %let currAIC=.; %let deltaAIC=.;
        %if %upcase(&aic_select)=YES %then %do;
           %if %sysfunc(exist(_aic_FWD&r)) %then %do;
              proc sql noprint; select coalesce(AIC_calc, AIC) into :currAIC from _aic_FWD&r; quit;
              %if %sysevalf(&currAIC ne .) and %sysevalf(&BaseAIC ne .) %then
                 %let deltaAIC=%sysevalf(&currAIC - &BaseAIC);
           %end;
        %end;

        %local reason score pass;
        %let pass=NO; %let reason=; %let score=-1;
        %if %sysevalf(&mxC >= &cie_threshold) %then %do; %let reason=CIE;    %let pass=YES; %let score=&mxC; %end;
        %else %if %sysevalf(&mxC >= &cie_half and &minP < &p_alpha) %then %do; %let reason=Hybrid; %let pass=YES; %let score=&mxC; %end;
        %else %if %sysevalf(&minP < &p_alpha) %then %do; %let reason=P;      %let pass=YES; %let score=%sysevalf(&cie_half - 0.01); %end;
        %else %if %sysevalf(&mxAbs >= &abs_threshold) %then %do; %let reason=ABS; %let pass=YES; %let score=&mxAbs; %end;
        %else %if %upcase(&aic_select)=YES and %sysevalf(&deltaAIC ne .) and %sysevalf(&deltaAIC <= &aic_delta) %then %do;
           %let reason=AIC; %let pass=YES; %let score=%sysevalf(-&deltaAIC);
        %end;

        %if &pass=YES %then %do;
           %if %sysevalf(&score > &best_score) %then %do;
              %let best_score=&score;
              %let best_var=&test;
              data _best_sel; set _chg; length Reason $20; Reason="&reason"; run;
           %end;
        %end;
     %end;

     %if %length(&best_var)=0 %then %do;
        %put NOTE: Forward iteration &iter - 추가 선정 없음 → 중단;
        %goto after_forward;
     %end;

     %let MINIMAL_SET=%sysfunc(compbl(&MINIMAL_SET &best_var));

     /* 로그 저장 (Exposure별 행 모두 보존) */
     data _iterlog;
       set _best_sel;
       Iteration=&iter;
       Beta_Base=Beta_ref;
       Beta_New=Beta_new;
       keep Iteration AddedVar Exposure Beta_Base Beta_New PctChange AbsChange Reason;
     run;
     proc append base=Minimal_Log data=_iterlog force; run;

     /* baseline 갱신 */
     %fit_model(varset=%sysfunc(compbl(&exposures &base_covars &MINIMAL_SET)),
                outpe=base_ref, label=BASEUP, wantAIC=YES);
     proc sql;
       create table _baseline as
       select EffectName, Beta as Beta_ref
       from base_ref
       where upcase(EffectName) in (%qlist(&exposures));
     quit;

     /* Remaining 업데이트 */
     %let tmp=;
     %do rr=1 %to %sysfunc(countw(&Remaining));
        %let rv=%scan(&Remaining,&rr);
        %if %upcase(&rv) ne %upcase(&best_var) %then %let tmp=&tmp &rv;
     %end;
     %let Remaining=%sysfunc(compbl(&tmp));
  %end;

  %after_forward:

  /* 최소 개수 강제 */
  %if %eval(%sysfunc(countw(&MINIMAL_SET)) < &min_select) %then %do;
     %put NOTE: MINIMAL_SET 개수 부족 → 강제 보충 (top_k_force=&top_k_force);
     data _cands_force;
       set CIE_Summary;
       if indexw(upcase("&MINIMAL_SET"), upcase(AddedVar))=0;
     run;
     proc sort data=_cands_force; by descending MaxAbsChange; run;
     data _force;
       set _cands_force(obs=&top_k_force);
       call symputx(cats('force_',_n_), AddedVar);
     run;
     %do fi=1 %to &top_k_force;
        %if %symexist(force_&fi) %then %do;
          %let addv=&&force_&fi;
          %if %length(&addv) %then %let MINIMAL_SET=%sysfunc(compbl(&MINIMAL_SET &addv));
        %end;
     %end;
  %end;
  %put NOTE: MINIMAL_SET 최종 = [&MINIMAL_SET];
%mend;
%forward_select;

/* ===== 선택/탈락 이유 요약 ===== */
proc sort data=Minimal_Log; by AddedVar; run;
proc sort data=CIE_Summary; by AddedVar; run;

data Selection_Decisions;
  merge CIE_Summary(in=a) Minimal_Log(in=b keep=AddedVar Reason rename=(AddedVar=AddedVar));
  by AddedVar;
  length Selected $3 Final_Reason $20;
  if b then do; Selected='YES'; Final_Reason=Reason; end;
  else do; Selected='NO'; Final_Reason=''; end;
run;

proc print data=Selection_Decisions; title "Selection Decisions (All Candidates)"; run;

/* ==== 결과 저장 ==== */
ods excel file="&out_xlsx" options(embedded_titles='yes');
ods excel options(sheet_name="Decisions");
proc print data=Selection_Decisions noobs; run;
ods excel options(sheet_name="MinimalLog");
proc print data=Minimal_Log noobs; run;
ods excel options(sheet_name="CIE_Summary");
proc print data=CIE_Summary noobs; run;
ods excel close;

ods pdf file="&out_pdf" style=journal;
title "Selection Decisions"; proc print data=Selection_Decisions noobs; run;
title "Forward Log"; proc print data=Minimal_Log noobs; run;
title "CIE Summary"; proc print data=CIE_Summary noobs; run;
ods pdf close;

%put NOTE: MINIMAL_SET = [&MINIMAL_SET];

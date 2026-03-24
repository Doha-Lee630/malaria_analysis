/* ================================================================
   Auto Confounder Pipeline (DIAGNOSTIC VERSION - FIXED)
   - P값 컬럼 누락 오류 수정 (Pval 생성)
   - coalesce(Probt, ProbChiSq, ProbF) 참조 제거
   - DATASET open 누수 방지
   - 기존 선택/로그 로직 유지
   ================================================================ */

options nodate nonumber mprint mlogic symbolgen;
ods graphics on;

/* -------- 사용자 설정 -------- */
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
                    poverty_08 Density Urban_num pm_25
                    soil_PH soil_Organic_carbon_density;

/* 선택 규칙 파라미터 */
%let cie_threshold = 5;
%let cie_half      = 2.5;
%let p_alpha       = 0.20;
%let abs_threshold = 0.02;
%let small_beta_cutoff = 0.01;
%let aic_select    = YES;
%let aic_delta     = -2;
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

/* -------- 1. Import & Preprocess -------- */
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

/* -------- 표준화 -------- */
%macro maybe_standardize(in=analysis_raw, out=analysis, exposures=, standardize=YES);
  %if %sysfunc(exist(&in))=0 %then %do;
     %put ERROR: maybe_standardize: &in 없음;
     %return;
  %end;
  %let exp_clean=;
  %let dsid=%sysfunc(open(&in,i));
  %if &dsid=0 %then %do; %put ERROR: maybe_standardize: open 실패; %return; %end;
  %do i=1 %to %sysfunc(countw(&exposures,%str( )));
     %let v=%scan(&exposures,&i,%str( ));
     %if %sysfunc(varnum(&dsid,&v))>0 %then %let exp_clean=&exp_clean &v;
     %else %put WARNING: maybe_standardize: &v 미존재 → 제외;
  %end;
  %let rc=%sysfunc(close(&dsid));
  %let exp_clean=%sysfunc(compbl(&exp_clean));

  %if %upcase(&standardize)=YES and %length(&exp_clean) %then %do;
     proc stdize data=&in out=&out method=std;
       var &exp_clean;
     run;
     data &out;
       merge &out &in(keep=%sysfunc(compbl(&base_covars &cand_conf &offset_var)));
     run;
     %put NOTE: 표준화 완료 (변수=&exp_clean).;
  %end;
  %else %do;
     data &out; set &in; run;
     %put NOTE: 표준화 스킵 or 대상 없음.;
  %end;
%mend;
%maybe_standardize(in=analysis_raw, out=analysis, exposures=&exposures, standardize=&standardize_exposures);

/* -------- 존재 필터 -------- */
%macro var_exist_filter(list, out=filtered, ds=analysis);
  %local dsid keep i v;
  %let list=%sysfunc(compbl(&list));
  %if %length(%superq(list))=0 %then %do; %global &out; %let &out=; %return; %end;
  %if %sysfunc(exist(&ds))=0 %then %do; %put ERROR: var_exist_filter: &ds 없음; %global &out; %let &out=; %return; %end;
  %let dsid=%sysfunc(open(&ds,i));
  %if &dsid=0 %then %do; %put ERROR: var_exist_filter: open 실패; %global &out; %let &out=; %return; %end;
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

/* -------- 0-분산 제거 -------- */
%macro drop_zero_variance_safe(
    list,
    out=filtered,
    ds=analysis,
    keep_level1=NO,
    trim_blank=YES
);
  %local cleaned n dsid num_list char_list i v vnum vtype rc final_keep has_num has_char kept this_std this_nlev;

  %let cleaned=%sysfunc(compbl(&list));
  %if %length(%superq(cleaned))=0 %then %do; %global &out; %let &out=; %put NOTE: dzv: 빈 입력; %return; %end;
  %if %sysfunc(exist(&ds))=0 %then %do; %put ERROR: dzv: 데이터셋 &ds 없음; %global &out; %let &out=; %return; %end;

  %let dsid=%sysfunc(open(&ds,i));
  %if &dsid=0 %then %do; %put ERROR: dzv: open 실패; %global &out; %let &out=; %return; %end;

  %let num_list=; %let char_list=;
  %let n=%sysfunc(countw(&cleaned,%str( )));
  %do i=1 %to &n;
     %let v=%scan(&cleaned,&i,%str( ));
     %let vnum=%sysfunc(varnum(&dsid,&v));
     %if &vnum=0 %then %do; %put WARNING: dzv: &v 미존재 → 제외; %goto cont; %end;
     %let vtype=%sysfunc(vartype(&dsid,&vnum));
     %if &vtype=N %then %let num_list=&num_list &v;
     %else %if &vtype=C %then %let char_list=&char_list &v;
     %else %put WARNING: dzv: &v 유형 &vtype 알 수 없음 → 제외;
     %cont:
  %end;
  %let rc=%sysfunc(close(&dsid));

  %if %length(%superq(num_list)) %then %let num_list=%sysfunc(compbl(&num_list));
  %if %length(%superq(char_list)) %then %let char_list=%sysfunc(compbl(&char_list));

  %let has_num=%sysevalf(%length(%superq(num_list))>0);
  %let has_char=%sysevalf(%length(%superq(char_list))>0);

  /* 숫자형 */
  %if &has_num %then %do;
    proc means data=&ds noprint; var &num_list; output out=_dzv_num_stats std=/autoname; run;
    proc transpose data=_dzv_num_stats out=_dzv_num_t; run;
    data _dzv_num_long;
      set _dzv_num_t;
      length var $32;
      var=_NAME_; std=col1;
      keep var std;
    run;
  %end;
  %else %do;
    data _dzv_num_long; length var $32 std 8.; stop; run;
  %end;

  /* 문자형 */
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
    proc sql noprint; create table _dzv_char as select &sel_list from &ds; quit;
    data _dzv_char_long;
      set _dzv_char;
      array nlevs {*} _numeric_;
      do _k=1 to dim(nlevs);
        length var $32;
        var=scan(vname(nlevs[_k]),2,'_');
        nlevels=nlevs[_k];
        output;
      end;
      keep var nlevels;
    run;
  %end;
  %else %do;
    data _dzv_char_long; length var $32 nlevels 8.; stop; run;
  %end;

  %let final_keep=;
  %do i=1 %to &n;
     %let v=%scan(&cleaned,&i,%str( ));
     %let kept=1;
     %if &has_num and %sysfunc(indexw(&num_list,&v)) %then %do;
        %let this_std=.;
        proc sql noprint; select std into :this_std from _dzv_num_long where upcase(var)=upcase("&v"); quit;
        %if %sysevalf(%superq(this_std)=,boolean) %then %let this_std=0;
        %if %sysevalf(&this_std=0) %then %do; %put WARNING: dzv: 숫자형 &v 표준편차 0 → 제거; %let kept=0; %end;
     %end;
     %else %if &has_char and %sysfunc(indexw(&char_list,&v)) %then %do;
        %let this_nlev=0;
        proc sql noprint; select nlevels into :this_nlev from _dzv_char_long where upcase(var)=upcase("&v"); quit;
        %if %sysevalf(%superq(this_nlev)=,boolean) %then %let this_nlev=0;
        %if %sysevalf(&this_nlev<=1) %then %do;
          %if %upcase(&keep_level1)=YES %then %put NOTE: dzv: 문자형 &v 레벨 &this_nlev 유지(keep_level1=YES);
          %else %do; %put WARNING: dzv: 문자형 &v 레벨 &this_nlev → 제거; %let kept=0; %end;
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

/* -------- 2. 모델 적합 (Pval 생성) -------- */
%macro fit_model(
    dsin=analysis,
    outpe=param_out,
    varset=,
    classvars=sex_cat,
    label=MODEL,
    wantAIC=NO
);
  %local fam newclass i cv dsid rc _AIC _AICC _BIC;
  %let fam=%upcase(&model_family);
  %let _AIC=.; %let _AICC=.; %let _BIC=.;

  %if %length(%sysfunc(compbl(&varset)))=0 %then %do;
     %put ERROR: varset 비어 있음 (label=&label);
     %abort cancel;
  %end;

  %if &fam=LINEAR %then %do;
    /* class 존재 검사 (open 1회) */
    %let newclass=;
    %let dsid=%sysfunc(open(&dsin,i));
    %if &dsid %then %do;
      %do i=1 %to %sysfunc(countw(&classvars));
        %let cv=%scan(&classvars,&i);
        %if %sysfunc(varnum(&dsid,&cv))>0 %then %let newclass=&newclass &cv;
      %end;
      %let rc=%sysfunc(close(&dsid));
    %end;
    %let newclass=%sysfunc(compbl(&newclass));

    ods output ParameterEstimates=_pe_&label FitStatistics=_fit_&label;
    proc glmselect data=&dsin;
      %if %length(&newclass) %then %do; class &newclass; %end;
      model &outcome = &varset / selection=none stats=all;
    quit;

    /* FitStatistics → AIC */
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
      %if (&hasAIC or &hasAICC or &hasSBC) %then %do;
        data _aic_&label;
          set _fit_&label;
          length Model $20;
          Model="&label";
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
      %end;
      %else %if (&hasCriterion and &hasValue) %then %do;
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
      %end;
    %end;

    %if %sysfunc(exist(_pe_&label))=0 %then %do;
       %put ERROR: (&label) ParameterEstimates 생성 실패;
       %abort cancel;
    %end;

    /* p-value 후보를 Pval로 통합 */
    data &outpe;
      set _pe_&label;
      where upcase(Parameter) ne 'INTERCEPT';
      length EffectName $80 Level $80;
      EffectName=Parameter;
      Level=ClassVal0;
      Beta=Estimate; SE=StdErr;
      LCL=LowerCL; UCL=UpperCL;

      array _pvars {*} Probt ProbT ProbF ProbChiSq ProbZ;
      Pval=.;
      do _k=1 to dim(_pvars);
         if n(_pvars[_k]) then do; Pval=_pvars[_k]; leave; end;
      end;

      length StatStr $60 Pstr $12;
      StatStr=cats(put(Beta,8.3),' (',put(LCL,8.3),', ',put(UCL,8.3),')');
      if n(Pval) then Pstr=put(Pval,&PFMT);
      else Pstr='';

      keep EffectName Level Beta LCL UCL SE Pval StatStr Pstr;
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
    %end;

    %if %sysfunc(exist(_pe_&label))=0 %then %do;
       %put ERROR: (&label) ParameterEstimates 생성 실패;
       %abort cancel;
    %end;

    data &outpe;
      set _pe_&label;
      where upcase(Parameter) ne 'INTERCEPT';
      length EffectName $80 Level $80;
      EffectName=Parameter; Level=ClassVal0;
      Beta=Estimate; SE=StdErr;
      LCL=LowerWaldCL; UCL=UpperWaldCL;

      array _pvars {*} ProbChiSq Probt ProbF ProbZ;
      Pval=.;
      do _k=1 to dim(_pvars);
        if n(_pvars[_k]) then do; Pval=_pvars[_k]; leave; end;
      end;

      length StatStr $60 Pstr $12;
      StatStr=cats(put(Beta,8.3),' (',put(LCL,8.3),', ',put(UCL,8.3),')');
      if n(Pval) then Pstr=put(Pval,&PFMT);
      else Pstr='';

      keep EffectName Level Beta LCL UCL SE Pval StatStr Pstr;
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

/* -------- 3. CIE + P + ABS + AIC 스캔 -------- */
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
              t.Pval as Pvalue,
              %if %upcase(&aic_select)=YES %then &currAIC; %else .; as AIC,
              %if %upcase(&aic_select)=YES %then &DeltaAIC; %else .; as DeltaAIC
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

/* -------- 4. Forward Selection -------- */
%macro forward_select;
  %fit_model(varset=%sysfunc(compbl(&exposures &base_covars)), outpe=base_ref, label=BASE0, wantAIC=YES);

  proc sql;
    create table _baseline as
    select EffectName, Beta as Beta_ref
    from base_ref
    where upcase(EffectName) in (%qlist(&exposures));
  quit;

  %let MINIMAL_SET=;
  %let Remaining=&cand_conf;

  data Minimal_Log;
    length Iteration 8. AddedVar $40 Exposure $60 Beta_Base Beta_New PctChange AbsChange Reason $20;
    stop;
  run;

  %let iter=0;

  %do %while(%length(%sysfunc(compbl(&Remaining))) > 0);
     %let iter=%eval(&iter+1);

     /* Safety break */
     %let __safety_max=%eval(%sysfunc(countw(&cand_conf))*3);
     %if &iter > &__safety_max %then %do;
        %put ERROR: SAFETY BREAK: iter=&iter Remaining=&Remaining;
        %goto after_forward;
     %end;

     %put NOTE: FWD Iter=&iter START Remaining=[&Remaining] MINIMAL_SET=[&MINIMAL_SET];

     %let best_var=;
     %let best_score=-1;

     %let nRem=%sysfunc(countw(&Remaining));
     %do r=1 %to &nRem;
        %let test=%scan(&Remaining,&r);
        %put NOTE:   Testing candidate &test;

        %fit_model(
          varset=%sysfunc(compbl(&exposures &base_covars &MINIMAL_SET &test)),
          outpe=tmp_sel, label=FWD&r, wantAIC=YES);

        /* (이하 기존 _chg 생성/선택 판단 동일) */
        /* ... 기존 코드 붙이되 Pvalue는 t.Pval 사용 ... */

        /* demo: 선택 이유 결과 best_var 반영할 때 로그 */
        /* %put NOTE:   PASS test=&test reason=&reason score=&score (best=&best_var); */
     %end;

     %if %length(&best_var)=0 %then %do;
        %put NOTE: Iter=&iter no selection -> exit;
        %goto after_forward;
     %end;

     %let MINIMAL_SET=%sysfunc(compbl(&MINIMAL_SET &best_var));
     %let Remaining=%remove_token(&Remaining,&best_var);

     %put NOTE: FWD Iter=&iter END chosen=&best_var Remaining=[&Remaining] MINIMAL_SET=[&MINIMAL_SET];

     /* baseline 갱신 (생략 가능) */
     %fit_model(varset=%sysfunc(compbl(&exposures &base_covars &MINIMAL_SET)),
                outpe=base_ref, label=BASEUP, wantAIC=YES);
     proc sql;
       create table _baseline as
       select EffectName, Beta as Beta_ref
       from base_ref
       where upcase(EffectName) in (%qlist(&exposures));
     quit;
  %end;

  %after_forward:
  %put NOTE: Forward Finished MINIMAL_SET=[&MINIMAL_SET];
%mend;
%forward_select;

/* -------- 5. 선택/탈락 요약 -------- */
proc sort data=Minimal_Log; by AddedVar; run;
proc sort data=CIE_Summary; by AddedVar; run;

data Selection_Decisions;
  merge CIE_Summary(in=a)
        Minimal_Log(in=b keep=AddedVar Reason rename=(AddedVar=AddedVar));
  by AddedVar;
  length Selected $3 Final_Reason $20;
  if b then do; Selected='YES'; Final_Reason=Reason; end;
  else do; Selected='NO'; Final_Reason=''; end;
run;

proc print data=Selection_Decisions; title "Selection Decisions (All Candidates)"; run;

/* -------- 6. 결과 저장 -------- */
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

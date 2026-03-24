/* ================================================================
   Auto Confounder Pipeline (DIAGNOSTIC VERSION)
   - 상세 탈락/선정 이유 테이블 생성
   - 다중 기준: CIE, Hybrid, P, Abs Change, AIC 개선, 최소·TopK 강제
   - 노출 표준화 옵션
   ================================================================ */

options nodate nonumber mprint mlogic symbolgen;
ods graphics on;

/* -------- 사용자 설정 (필요시 수정) -------- */
%let in_csv       = C:\Users\muhan\Desktop\대학원\말라리아with교수님\말라리아\Total.csv;
%let out_xlsx     = C:\Users\muhan\Desktop\대학원\말라리아with교수님\말라리아\malaria_auto_models_diag.xlsx;
%let out_pdf      = C:\Users\muhan\Desktop\대학원\말라리아with교수님\말라리아\malaria_auto_models_diag.pdf;
%let out_figs     = C:\Users\muhan\Desktop\대학원\말라리아with교수님\말라리아\malaria_figs;

%let outcome      = New_num_sqrt;
%let model_family = LINEAR;   /* LINEAR | POISSON (AIC fallback은 LINEAR만) */
%let offset_var   = ;

%let exposures    = hos_dis_km built_dis_mean nightlight_mean culti_dis_mean;
%let base_covars  = Age_at_baseline sex_cat;

/* 확장 후보 */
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
%let abs_threshold = 0.02;       /* 절대 계수 변화 */
%let small_beta_cutoff = 0.01;   /* 분모 보정 */
%let aic_select    = YES;        /* YES/NO */
%let aic_delta     = -2;         /* AIC 감소 임계 (음수) */
%let min_select    = 3;
%let top_k_force   = 3;
%let max_select    = 15;
%let standardize_exposures = YES;   /* YES → CIE 계산용 표준화 */

/* 기타 */
%let sensitivity_drop = ;
%let corr_extra = ;
%let PFMT = pvalue6.3;

%global MINIMAL_SET RemainingAfterMinimal FullSet;
%let MINIMAL_SET=; %let RemainingAfterMinimal=; %let FullSet=;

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

/* 노출 표준화 (CIE 계산 안정성 ↑) */
%macro maybe_standardize;
  %if %upcase(&standardize_exposures)=YES %then %do;
    proc stdize data=analysis_raw out=analysis method=std;
      var &exposures;
    run;
    data analysis;
      merge analysis analysis_raw(keep=%sysfunc(compbl(&base_covars &cand_conf &offset_var)));
    run;
    %put NOTE: Exposures standardized (mean 0, sd 1) for CIE.;
  %end;
  %else %do;
    data analysis; set analysis_raw; run;
  %end;
%mend;
%maybe_standardize;

/* ----- 존재 & 0분산 체크 재사용 ----- */
%macro var_exist_filter(list, out=filtered);
  %local keep i v;
  %let keep=;
  %do i=1 %to %sysfunc(countw(&list));
     %let v=%scan(&list,&i);
     %if %sysfunc(varnum(%sysfunc(open(work.analysis)), &v))>0 %then %let keep=&keep &v;
     %else %put WARNING: 변수 &v 미존재 → 제외;
  %end;
  %global &out; %let &out=%sysfunc(compbl(&keep));
%mend;
%var_exist_filter(&exposures, out=exposures);
%var_exist_filter(&base_covars, out=base_covars);
%var_exist_filter(&cand_conf, out=cand_conf);

/* ================================================================
   Robust zero-variance filter
   - Numeric: 표준편차 0 → 제외
   - Character: 고유 비빈값(distinct non-missing level) 1 이하 → 제외
   - 존재하지 않는 변수 / 빈 리스트 안전 처리
   Usage: %drop_zero_variance(list, out=filtered, ds=analysis);
================================================================ */

/* =======================================================================
   drop_zero_variance_safe
   - Numeric: 표준편차 == 0 → 제거
   - Character: (non-missing distinct level) <=1 → 제거 (옵션으로 유지 가능)
   - 빈 리스트 / 존재하지 않는 변수 모두 안전 처리
   Parameters:
      list=        공백 구분 변수 목록
      out=         결과(유지된 변수들) 저장할 전역 매크로 변수명 (기본 filtered)
      ds=          대상 데이터셋 (기본 analysis)
      keep_level1= NO|YES  (문자형 변수가 레벨 1 뿐이어도 유지할지)
      trim_blank=  YES|NO  (문자형 레벨 계산 시 공백/빈 제거)
   ======================================================================= */

%macro drop_zero_variance_safe(
    list,
    out=filtered,
    ds=analysis,
    keep_level1=NO,
    trim_blank=YES
);

  %local cleaned n i v dsid num_list char_list vnum vtype rc final_keep
         has_num has_char this_std this_nlev is_kept;

  %let cleaned=%sysfunc(compbl(&list));

  %if %length(%superq(cleaned))=0 %then %do;
     %put NOTE: drop_zero_variance_safe(&out): 입력 리스트 비어 있음 -> 빈 결과 반환;
     %global &out; %let &out=;
     %return;
  %end;

  %if %sysfunc(exist(&ds))=0 %then %do;
     %put ERROR: drop_zero_variance_safe: 데이터셋 &ds 존재하지 않음.;
     %global &out; %let &out=;
     %return;
  %end;

  %let dsid=%sysfunc(open(&ds,i));
  %if &dsid=0 %then %do;
     %put ERROR: drop_zero_variance_safe: &ds open 실패. SYSMSG=%sysfunc(sysmsg());
     %global &out; %let &out=;
     %return;
  %end;

  %let num_list=;
  %let char_list=;
  %let n=%sysfunc(countw(&cleaned,%str( )));

  /* 1. 유형 분리 */
  %do i=1 %to &n;
     %let v=%scan(&cleaned,&i,%str( ));
     %let vnum=%sysfunc(varnum(&dsid,&v));
     %if &vnum=0 %then %do;
        %put WARNING: drop_zero_variance_safe: 변수 &v 미존재 -> 제외;
        %goto nextvar;
     %end;
     %let vtype=%sysfunc(vartype(&dsid,&vnum));
     %if &vtype = N %then %let num_list=&num_list &v;
     %else %if &vtype = C %then %let char_list=&char_list &v;
     %else %put WARNING: drop_zero_variance_safe: 변수 &v 알 수 없는 유형(&vtype) -> 무시;
     %nextvar:
  %end;

  %let rc=%sysfunc(close(&dsid));

  /* 2. 공백 압축 (비어있으면 건너뜀) */
  %if %length(%superq(num_list)) %then %let num_list=%sysfunc(compbl(&num_list));
  %if %length(%superq(char_list)) %then %let char_list=%sysfunc(compbl(&char_list));

  %let has_num=%sysevalf(%length(%superq(num_list))>0);
  %let has_char=%sysevalf(%length(%superq(char_list))>0);

  /* 3. 숫자형 표준편차 */
  %if &has_num %then %do;
     proc means data=&ds noprint;
       var &num_list;
       output out=_dzv_num_stats std= / autoname;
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
     data _dzv_num_long; length var $32 std 8.; stop; run;
  %end;

  /* 4. 문자형 레벨 수 */
  %if &has_char %then %do;
     /* 각 문자형 변수별 distinct 카운트 */
     %local sel_list;
     %let sel_list=;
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
          var = scan(vname(nlevs[_i]),2,'_'); /* nlev_<var> */
          nlevels = nlevs[_i];
          output;
       end;
       keep var nlevels;
     run;
  %end;
  %else %do;
     data _dzv_char_long; length var $32 nlevels 8.; stop; run;
  %end;

  /* 5. 유지/제거 결정 */
  %let final_keep=;
  %do i=1 %to &n;
     %let v=%scan(&cleaned,&i,%str( ));
     %let is_kept=1;

     /* 숫자형? */
     %if &has_num and %sysfunc(indexw(&num_list,&v)) %then %do;
        %local this_std;
        %let this_std=.;
        proc sql noprint; select std into :this_std from _dzv_num_long where upcase(var)=upcase("&v"); quit;
        %if %sysevalf(%superq(this_std)=,boolean) %then %let this_std=0;
        %if %sysevalf(&this_std=0) %then %do;
           %put WARNING: drop_zero_variance_safe: 숫자형 &v 표준편차 0 → 제외;
           %let is_kept=0;
        %end;
     %end;
     /* 문자형? */
     %else %if &has_char and %sysfunc(indexw(&char_list,&v)) %then %do;
        %local this_nlev keep1;
        %let this_nlev=0;
        proc sql noprint; select nlevels into :this_nlev from _dzv_char_long where upcase(var)=upcase("&v"); quit;
        %if %sysevalf(%superq(this_nlev)=,boolean) %then %let this_nlev=0;
        %if %sysevalf(&this_nlev <= 1) %then %do;
           %if %upcase(&keep_level1)=YES %then %do;
              %put NOTE: drop_zero_variance_safe: 문자형 &v 레벨 &this_nlev (≤1) 이지만 keep_level1=YES → 유지;
           %end;
           %else %do;
              %put WARNING: drop_zero_variance_safe: 문자형 &v 레벨 &this_nlev (≤1) → 제외;
              %let is_kept=0;
           %end;
        %end;
     %end;

     %if &is_kept=1 %then %let final_keep=&final_keep &v;
  %end;

  %let final_keep=%sysfunc(compbl(&final_keep));
  %global &out;
  %let &out=&final_keep;

  %put NOTE: drop_zero_variance_safe 결과 &out = <&final_keep>;

%mend;
%drop_zero_variance(&exposures, out=exposures);
%drop_zero_variance(&base_covars, out=base_covars);
%drop_zero_variance(&cand_conf, out=cand_conf);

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
  %let _AIC=.; %let _AICC=.; %let _AICc=.; %let _BIC=.;

  %if %length(%sysfunc(compbl(&varset)))=0 %then %do;
     %put ERROR: varset 비어 있음 (label=&label);
     %abort cancel;
  %end;

  %if &fam=LINEAR %then %do;
    /* CLASS 실제 존재 필터 */
    %let newclass=;
    %do i=1 %to %sysfunc(countw(&classvars));
      %let cv=%scan(&classvars,&i);
      %if %sysfunc(varnum(%sysfunc(open(&dsin)),&cv))>0 %then %let newclass=&newclass &cv;
    %end;
    %let newclass=%sysfunc(compbl(&newclass));

    ods output ParameterEstimates=_pe_&label
               FitStatistics=_fit_&label;
    proc glmselect data=&dsin;
      %if %length(&newclass) %then %do; class &newclass; %end;
      model &outcome = &varset / selection=none stats=all;
    quit;

    /* AIC 추출 (형태 자동 감지) */
    %if %upcase(&wantAIC)=YES %then %do;
      %if %sysfunc(exist(_fit_&label)) %then %do;
        /* 변수 목록 파악 */
        proc contents data=_fit_&label noprint out=_fitvars_&label(keep=name); run;

        /* wide 형태인지 검사 (AIC 열 존재?) */
        %local hasAIC hasAICC hasAICc hasSBC hasBIC hasCriterion hasValue;
        %let hasAIC=0; %let hasAICC=0; %let hasAICc=0; %let hasSBC=0; %let hasBIC=0;
        %let hasCriterion=0; %let hasValue=0;

        data _null_;
          set _fitvars_&label;
          length nm $32; nm=upcase(name);
          if nm='AIC' then call symputx('hasAIC',1);
          if nm='AICC' then call symputx('hasAICC',1);
          if nm='AICC' then call symputx('hasAICc',1);
          if nm in ('SBC','BIC') then call symputx('hasSBC',1);
          if nm='BIC' then call symputx('hasBIC',1);
          if nm='CRITERION' then call symputx('hasCriterion',1);
          if nm='VALUE' then call symputx('hasValue',1);
        run;

        %if (&hasAIC or &hasAICC or &hasSBC or &hasBIC) %then %do;
          /* Wide */
          data _aic_&label;
            set _fit_&label;
            length Model $20;
            Model="&label";
            AIC  = %sysfunc(ifc(&hasAIC, AIC, .));
            AICc = %sysfunc(ifc(&hasAICC, AICC, .));
            BIC  = .;
            %if &hasSBC %then %do; if missing(BIC) then BIC = SBC; %end;
            %if &hasBIC %then %do; if missing(BIC) then BIC = BIC; %end;
          run;
          proc sql noprint;
            %if &hasAIC %then %do; select AIC into :_AIC from _aic_&label; %end;
            %if (&hasAICC) %then %do; select AICc into :_AICC from _aic_&label; %end;
            %if &hasSBC or &hasBIC %then %do; select BIC into :_BIC from _aic_&label; %end;
          quit;
          %put NOTE: (&label) FitStats wide 형식 감지 → AIC=&_AIC AICc=&_AICC BIC=&_BIC;
        %end;
        %else %if (&hasCriterion and &hasValue) %then %do;
          /* Long */
            proc sql noprint;
              create table _aic_&label as
              select " &label" as Model length=20,
                     max(case when upcase(Criterion)='AIC'  then Value end) as AIC,
                     max(case when upcase(Criterion)='AICC' then Value end) as AICc,
                     max(case when upcase(Criterion) in ('SBC','BIC') then Value end) as BIC
              from _fit_&label;
              select AIC into :_AIC from _aic_&label;
              select AICc into :_AICC from _aic_&label;
              select BIC into :_BIC from _aic_&label;
            quit;
            %put NOTE: (&label) FitStats long 형식 감지 → AIC=&_AIC AICc=&_AICC BIC=&_BIC;
        %end;
        %else %do;
          %put WARNING: (&label) FitStatistics 테이블 구조 미인식 → AIC 계산 생략(수동 계산 고려).;
        %end;

      %end;
      %else %put WARNING: (&label) _fit_&label 존재 안함 → AIC 생략.;
    %end;

    /* ParameterEstimates 정리 */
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
      model &outcome = &varset / dist=poisson link=log
        %if %length(&offset_var) %then offset=&offset_var;;
    run; quit;
    %if %upcase(&wantAIC)=YES and %sysfunc(exist(_fit_&label)) %then %do;
      /* GENMOD: Criterion/Value long 형식 */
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
/* 안전한 qlist: 공백/빈 목록 방어, 대문자 변환, 콤마+따옴표 정확히 출력 */
%macro qlist(list);
  %local cleaned n i token out;
  %let cleaned=%sysfunc(compbl(&list));           /* 연속공백 압축 */
  %if %length(&cleaned)=0 %then %do;
     /* 빈 경우에도 SQL 문법이 깨지지 않도록 불가능한 값 리턴 */
     "___NO_VAR___"
     %return;
  %end;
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
  /* Base */
  %fit_model(varset=%sysfunc(compbl(&exposures &base_covars)), outpe=base_all, label=BASE, wantAIC=YES);
  /* Base AIC */
  %if %sysfunc(exist(_aic_BASE)) %then %do;
     proc sql noprint; select AIC into :BaseAIC from _aic_BASE; quit;
     %put NOTE: Base AIC = &BaseAIC;
  %end;

  /* 베이스 AIC 가져온 직후 */
%if %sysevalf(%superq(BaseAIC)=,boolean) %then %let BaseAIC=.;

/* 1. AIC 매크로 변수 안전 세팅 */
%if %sysevalf(%superq(currAIC)=,boolean) %then %let currAIC=.;
%if %sysevalf(%superq(BaseAIC)=,boolean) %then %let BaseAIC=.;

/* 2. DeltaAIC 사전 계산 (둘 다 숫자일 때만) */
%let DeltaAIC=.;
%if %sysevalf(%superq(currAIC)=,boolean)=0 and
    %sysevalf(%superq(BaseAIC)=,boolean)=0 and
    %sysevalf(&currAIC ne .) and %sysevalf(&BaseAIC ne .) %then %do;
   %let DeltaAIC=%sysevalf(&currAIC - &BaseAIC);
%end;

/* 3. CIE / 변동 계산용 _delta 생성 (AIC 관련은 매크로 상수로 삽입) */
proc sql;
  create table _delta as
  select 
        t.EffectName              as Exposure length=60,
        b.Beta_base,
        t.Beta                    as Beta_new,
        "&var"                    as AddedVar length=40,
        /* 퍼센트 변화 (CIE) */
        case 
          when abs(b.Beta_base) < &small_beta_cutoff 
             then ((t.Beta - b.Beta_base)/&small_beta_cutoff)*100
          else ((t.Beta - b.Beta_base)/b.Beta_base)*100
        end                         as PctChange,
        (t.Beta - b.Beta_base)      as AbsChange,
        /* p-value 컬럼 이름이 환경에 따라 다를 수 있으니 coalesce */
        coalesce(t.Probt, t.ProbChiSq) as Pvalue,
        /* AIC / DeltaAIC: 둘 다 매크로에서 숫자로(혹은 .) 치환됨 */
        %if %upcase(&aic_select)=YES %then %do;
           &currAIC                as AIC,
           &DeltaAIC               as DeltaAIC
        %end;
  from tmp_cie t
       inner join _base_ref b
         on upcase(t.EffectName)=upcase(b.EffectName);
quit;

/* 4. AIC를 선택하지 않은 경우 컬럼 강제로 추가(NA 유지) */
%if %upcase(&aic_select) ne YES %then %do;
  data _delta; set _delta;
    AIC = .; DeltaAIC = .;
  run;
%end;

/* 5. append */
proc append base=CIE_Log data=_delta force; run;

  proc sql;
    create table _base_ref as
    select EffectName, Beta as Beta_base
    from base_all
    where upcase(EffectName) in (%qlist(&exposures));
  quit;

  data CIE_Log; length AddedVar $40 Exposure $60 Beta_base Beta_new PctChange AbsChange Pvalue AIC DeltaAIC 8.; stop; run;

  %let nCand=%sysfunc(countw(&cand_conf));
  %do i=1 %to &nCand;
     %let var=%scan(&cand_conf,&i);
     %fit_model(varset=%sysfunc(compbl(&exposures &base_covars &var)),
                outpe=tmp_cie, label=TMP&i, wantAIC=YES);

     /* AIC 추출 */
     %local currAIC;
     %let currAIC=.;
     %if %sysfunc(exist(_aic_TMP&i)) %then %do;
        proc sql noprint; select AIC into :currAIC from _aic_TMP&i; quit;
     %end;

     proc sql;
       create table _delta as
       select t.EffectName as Exposure length=60,
              b.Beta_base,
              t.Beta as Beta_new,
              "&var" as AddedVar length=40,
              case when abs(b.Beta_base)<&small_beta_cutoff then ((t.Beta - b.Beta_base)/&small_beta_cutoff)*100
                   else ((t.Beta - b.Beta_base)/b.Beta_base)*100 end as PctChange,
              (t.Beta - b.Beta_base) as AbsChange,
              coalesce(Probt, ProbChiSq) as Pvalue,
              &currAIC as AIC,
              (&currAIC - &BaseAIC) as DeltaAIC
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
           sum(abs(PctChange) >= &cie_threshold)   as CountAboveMain,
           sum(abs(PctChange) >= &cie_half)        as CountAboveHalf,
           sum(abs(AbsChange) >= &abs_threshold)   as CountAbsMet
    from CIE_Log
    group by AddedVar
    order by MaxAbsChange desc;
  quit;
%mend;
%scan_candidates;

/* ========== 4. Forward + 사유 로깅 ========== */
%macro forward_select;
  %fit_model(varset=%sysfunc(compbl(&exposures &base_covars)), outpe=base_ref, label=BASE0);
  proc sql;
    create table _baseline as
    select EffectName, Beta as Beta_ref
    from base_ref
    where upcase(EffectName) in (%qlist(&exposures));
  quit;

  %global MINIMAL_SET;
  %let MINIMAL_SET=;
  %let Remaining=&cand_conf;
  data Minimal_Log; length Iteration 8. AddedVar $40 Exposure $60 Beta_Base Beta_New PctChange AbsChange Pvalue DeltaAIC Reason $20; stop; run;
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
        %fit_model(varset=%sysfunc(compbl(&exposures &base_covars &MINIMAL_SET &test)), outpe=tmp_sel, label=FWD&r);

        /* 변동 계산 */
        proc sql;
          create table _chg as
          select t.EffectName as Exposure length=60,
                 b.Beta_ref,
                 t.Beta as Beta_new,
                 "&test" as AddedVar length=40,
                 case when abs(b.Beta_ref)<&small_beta_cutoff then ((t.Beta - b.Beta_ref)/&small_beta_cutoff)*100
                      else ((t.Beta - b.Beta_ref)/b.Beta_ref)*100 end as PctChange,
                 (t.Beta - b.Beta_ref) as AbsChange,
                 coalesce(Probt, ProbChiSq) as Pvalue
          from tmp_sel t
          inner join _baseline b
            on upcase(t.EffectName)=upcase(b.EffectName);
        quit;

        /* 요약 */
        proc sql noprint;
          select max(abs(PctChange)), max(abs(AbsChange)), min(Pvalue)
            into :mxC, :mxAbs, :minP from _chg;
        quit;

        /* AIC (옵션) */
        %local currAIC deltaAIC;
        %let currAIC=.; %let deltaAIC=.;
        %if %upcase(&aic_select)=YES %then %do;
          /* Full with candidate test */
          %fit_model(varset=%sysfunc(compbl(&exposures &base_covars &MINIMAL_SET &test)), outpe=_aic_tmp, label=AICtmp, wantAIC=YES);
          %if %sysfunc(exist(_aic_AICtmp)) %then %do;
             proc sql noprint; select AIC into :currAIC from _aic_AICtmp; quit;
             %let deltaAIC=%sysevalf(&currAIC - &BaseAIC);
          %end;
        %end;

        /* 선택 여부 판정 */
        %local reason score pass;
        %let reason=;
        %let pass=NO;
        %if %sysevalf(&mxC >= &cie_threshold) %then %do; %let reason=CIE;    %let pass=YES; %let score=&mxC; %end;
        %else %if %sysevalf(&mxC >= &cie_half and &minP < &p_alpha) %then %do; %let reason=Hybrid; %let pass=YES; %let score=&mxC; %end;
        %else %if %sysevalf(&minP < &p_alpha) %then %do; %let reason=P;      %let pass=YES; %let score=%sysevalf(&cie_half - 0.01); %end;
        %else %if %sysevalf(&mxAbs >= &abs_threshold) %then %do; %let reason=ABS; %let pass=YES; %let score=&mxAbs; %end;
        %else %if %upcase(&aic_select)=YES and %sysevalf(&deltaAIC <= &aic_delta) %then %do; %let reason=AIC; %let pass=YES; %let score=%sysevalf(-&deltaAIC); %end;

        %if &pass=YES %then %do;
           %if %sysevalf(&score > &best_score) %then %do;
              %let best_score=&score;
              %let best_var=&test;
              data _best_sel; set _chg; length Reason $20; Reason="&reason"; run;
           %end;
        %end;
     %end;

     %if %length(&best_var)=0 %then %do;
        %put NOTE: Forward iteration &iter ? 추가 기준 충족 없음 → 중단;
        %goto after_forward;
     %end;

     /* 채택 */
     %let MINIMAL_SET=%sysfunc(compbl(&MINIMAL_SET &best_var));
     /* 로그 */
     data _iterlog;
       set _best_sel;
       Iteration=&iter;
       Beta_Base=Beta_ref;
       Beta_New=Beta_new;
       PctChange=PctChange;
       AbsChange=AbsChange;
       Pvalue=coalesce(.); /* 개별 Pvalue는 _best_sel내 각 행 → Exposure별; 하나만 남음 */
       Reason=Reason;
       keep Iteration AddedVar Exposure Beta_Base Beta_New PctChange AbsChange Reason;
     run;
     proc append base=Minimal_Log data=_iterlog force; run;

     /* baseline 갱신 (새 모델) */
     %fit_model(varset=%sysfunc(compbl(&exposures &base_covars &MINIMAL_SET)), outpe=base_ref, label=BASEUP);
     proc sql;
       create table _baseline as
       select EffectName, Beta as Beta_ref
       from base_ref
       where upcase(EffectName) in (%qlist(&exposures));
     quit;

     /* Remaining 업데이트 */
     %let tmp=;
     %do r=1 %to %sysfunc(countw(&Remaining));
        %let rv=%scan(&Remaining,&r);
        %if %upcase(&rv) ne %upcase(&best_var) %then %let tmp=&tmp &rv;
     %end;
     %let Remaining=&tmp;
  %end;

  %after_forward:

  /* 최소 개수 강제 or top_k_force */
  %if %eval(%sysfunc(countw(&MINIMAL_SET)) < &min_select) %then %do;
     %put NOTE: MINIMAL_SET 개수 부족 → 강제 보충 (top_k_force=&top_k_force);
     data _cands_force;
       set CIE_Summary;
       if indexw(upcase("&MINIMAL_SET"), upcase(AddedVar))=0;
     run;
     proc sort data=_cands_force; by descending MaxAbsChange; run;
     data _force;
       set _cands_force(obs=%sysfunc(max(&top_k_force, %eval(&min_select - %sysfunc(countw(&MINIMAL_SET)))) ));
       call symputx(cats('force_',_n_), AddedVar);
     run;
     %local fi addv;
     %do fi=1 %to &top_k_force;
        %let addv=&&force_&fi;
        %if %length(&addv) %then %let MINIMAL_SET=%sysfunc(compbl(&MINIMAL_SET &addv));
     %end;
  %end;

  %put NOTE: MINIMAL_SET 최종 = [&MINIMAL_SET];
%mend;
%forward_select;

/* ===== 선택/탈락 이유 요약 테이블 (모든 후보) ===== */
data Selection_Decisions;
  merge
    CIE_Summary(in=a rename=(AddedVar=Var))
    (select distinct AddedVar as Var, Reason from Minimal_Log)
  ;
  by Var;
  length Selected $3 Final_Reason $20;
  if Reason ne '' then do; Selected='YES'; Final_Reason=Reason; end;
  else Selected='NO';
run;

/* ==== 이후: (간단) 모델들 / Forest / Excel & PDF 출력 (필요 시 기존 구조 재사용) ==== */
/* ... (여기서는 길이 제한상 핵심 진단 테이블 중심으로 마무리; 필요하면 이전 FLEX 모델 결합 코드 그대로 붙여 사용) */

proc print data=Selection_Decisions; title "Selection Decisions (All Candidates)"; run;

/* 저장: Excel/PDF (진단 테이블 위주) */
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

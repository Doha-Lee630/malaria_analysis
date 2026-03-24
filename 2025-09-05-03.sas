/* ================================================================
   One-click: 표와 그림을 채워주는 안전 버전 (베타값, IRR 변환 없음)
   - 엑셀: Table1(기술통계), Table2(모형비교), Table3(상관표)
   - 그림: 히스토그램/박스플롯, 포레스트플롯, 상관 히트맵(+옵션 지도)
   - GLM: CLASS ref 옵션 사용하지 않음(호환성↑), 포맷 미사용(오류↓)
   ================================================================ */

options nodate nonumber mprint;
ods graphics on;

/* 경로 설정 */
%let in_csv  = C:\Users\muhan\Desktop\대학원\말라리아with교수님\말라리아\Total.csv;
%let out_xlsx= C:\Users\muhan\Desktop\대학원\말라리아with교수님\말라리아\malaria_quick_report.xlsx;
%let out_figs= C:\Users\muhan\Desktop\대학원\말라리아with교수님\말라리아\malaria_figs;  /* 폴더가 있어야 합니다. */

/* 핵심 변수 설정 (필요시 바꾸세요) */
%let y_var   = New_num_sqrt;
%let age_var = Age_at_baseline;
%let sex_var = sex;

/* 모델 변수 (여기 목록만 바꾸면 내용이 풍부해집니다) */
%let predictors_cont = hos_dis_km built_dis_mean nightlight_mean culti_dis_mean;
%let predictors_class= age_grp sex_cat;  /* GLM 호환: ref 지정하지 않음 */

/* 0) 파일 확인 */
%macro assert_file_exists(path);
  %if %sysfunc(fileexist(&path))=0 %then %do; %put ERROR: 파일 없음: &path; %abort cancel; %end;
%mend;
%assert_file_exists(&in_csv);

/* 1) Import */
proc import datafile="&in_csv" out=work.total_data dbms=csv replace;
  guessingrows=max;
run;

/* 2) 전처리: 성별/연령대 + 필요 변수 필터 */
data work.total_prep;
  set work.total_data;

  /* 성별 매핑: 1=Male, 2=Female (숫자/문자 모두 대비) */
  length sex_cat $6;
  if vtype(&sex_var)='C' then do;
    select (upcase(strip(&sex_var)));
      when ('1','M','MALE','남','남자')  sex_cat='Male';
      when ('2','F','FEMALE','여','여자') sex_cat='Female';
      otherwise sex_cat='';
    end;
  end;
  else do;
    if &sex_var=1 then sex_cat='Male';
    else if &sex_var=2 then sex_cat='Female';
    else sex_cat='';
  end;

  /* 연령 그룹: 2, 3-4, 5-6, 7 */
  length age_grp $8;
  if      2 <= &age_var < 3 then age_grp='2';
  else if 3 <= &age_var < 5 then age_grp='3-4';
  else if 5 <= &age_var < 7 then age_grp='5-6';
  else if 7 <= &age_var < 8 then age_grp='7';
  else age_grp='';

  /* 종속변수 결측 제거 */
  if missing(&y_var) then delete;
run;

/* 3) Table 1: 기술통계(전체 + 연령/성별 크로스) → 엑셀 */
ods excel file="&out_xlsx" options(embedded_titles='yes');

ods excel options(sheet_name="Table1_overall");
title "Table 1. Overall descriptive statistics";
proc means data=work.total_prep n nmiss mean std min p25 median p75 max;
  var &y_var &predictors_cont;
run;

ods excel options(sheet_name="Table1_by_age_sex");
title "Table 1b. Descriptives by age group and sex";
proc means data=work.total_prep n mean std;
  class age_grp sex_cat;
  var &y_var &predictors_cont;
run;

/* 4) 모델 적합 (GLM, solution) → 베타(95%CI) & p */
%macro run_glm(model_id=, class_vars=, cont_vars=);
  %local hasc;
  %let hasc=0; %if %length(&class_vars) %then %let hasc=1;

  proc glm data=work.total_prep;
    %if &hasc %then %do; class &class_vars; %end;
    model &y_var = %sysfunc(coalescec(&class_vars, )) %sysfunc(coalescec(&cont_vars, )) / solution;
    ods output ParameterEstimates=work.pe_&model_id;
  quit;

  /* 파라미터 파싱 → Factor/Level, 베타/CI, p */
  data work.parm_&model_id;
    set work.pe_&model_id;
    length Parameter_c $200 Factor $80 Level $80;
    Parameter_c = coalescec(Parameter, "");
    Factor = scan(Parameter_c, 1, ' ');
    if lengthn(Parameter_c) > lengthn(Factor) then
      Level = strip(substr(Parameter_c, lengthn(Factor)+2));
    else Level = '';
    if upcase(Factor)='INTERCEPT' then delete;

    Beta = Estimate; LCL = Estimate - 1.96*StdErr; UCL = Estimate + 1.96*StdErr;
    length EffStr $60 Pstr $12;
    EffStr = cats(put(Beta,8.3),' (',put(LCL,8.3),', ',put(UCL,8.3),')');
    Pstr = put(Probt, pvalue6.3);

    /* 보기용 라벨(간단 버전) */
    length RiskFactor $80;
    select (lowcase(Factor));
      when ('age_grp')          RiskFactor='Age, years';
      when ('sex_cat')          RiskFactor='Sex';
      when ('hos_dis_km')       RiskFactor='Distance to hospital (km)';
      when ('built_dis_mean')   RiskFactor='Distance to built-up (mean)';
      when ('nightlight_mean')  RiskFactor='Nightlight (mean)';
      when ('culti_dis_mean')   RiskFactor='Distance to cultivation (mean)';
      otherwise RiskFactor=Factor;
    end;

    keep RiskFactor Level EffStr Pstr Factor;
    rename EffStr=&model_id._Eff Pstr=&model_id._P;
  run;
%mend;

/* Model1: 연속만 */
%run_glm(model_id=Model1, class_vars=,              cont_vars=&predictors_cont);
/* Model2: 연령/성별 + 연속 */
%run_glm(model_id=Model2, class_vars=&predictors_class, cont_vars=&predictors_cont);

/* 5) Model1 vs Model2 병합 표 */
proc sql;
  create table work.model_join as
  select coalesce(a.RiskFactor,b.RiskFactor) as RiskFactor length=80,
         coalesce(a.Level,b.Level)           as Level      length=80,
         a.Model1_Eff, a.Model1_P,
         b.Model2_Eff, b.Model2_P
  from work.parm_Model1 a
  full join work.parm_Model2 b
    on upcase(a.RiskFactor)=upcase(b.RiskFactor) and a.Level=b.Level
  order by case
             when upcase(coalesce(a.RiskFactor,b.RiskFactor))='AGE, YEARS' then 1
             when upcase(coalesce(a.RiskFactor,b.RiskFactor))='SEX' then 2
             when upcase(coalesce(a.RiskFactor,b.RiskFactor))='DISTANCE TO HOSPITAL (KM)' then 3
             when upcase(coalesce(a.RiskFactor,b.RiskFactor))='DISTANCE TO BUILT-UP (MEAN)' then 4
             when upcase(coalesce(a.RiskFactor,b.RiskFactor))='NIGHTLIGHT (MEAN)' then 5
             when upcase(coalesce(a.RiskFactor,b.RiskFactor))='DISTANCE TO CULTIVATION (MEAN)' then 6
             else 99
           end,
           case when coalesce(a.Level,b.Level)='' then 0 else 1 end,
           Level;
quit;

ods excel options(sheet_name="Table2_models");
title "Table 2. Linear models (beta with 95% CI and P)";
proc print data=work.model_join noobs label;
  var RiskFactor Level Model1_Eff Model1_P Model2_Eff Model2_P;
  label RiskFactor="Risk factor" Level="Level"
        Model1_Eff="Model 1: Beta (95% CI)" Model1_P="P"
        Model2_Eff="Model 2: Beta (95% CI)" Model2_P="P";
run;

/* 6) 상관행렬 표 + 히트맵용 데이터 */
%let corr_vars = &predictors_cont;

proc corr data=work.total_prep pearson nosimple outp=corr_raw noprint;
  var &corr_vars;
run;

/* 긴 형태로 변환 */
data work.corr_long;
  set corr_raw;
  if _TYPE_='CORR';
  array v {*} &corr_vars;
  length X Y $40;
  do i=1 to dim(v);
    X=_NAME_;
    Y=vname(v{i});
    R=v{i};
    output;
  end;
  keep X Y R;
run;

ods excel options(sheet_name="Table3_correlations");
title "Table 3. Pearson correlations";
proc sort data=work.corr_long; by X Y; run;
proc print data=work.corr_long(obs=1000) noobs; /* 필요 시 잘라보기 */
run;

ods excel close;

/* 7) 그림 저장 경로 지정 */
ods listing gpath="&out_figs";

/* Fig 1: 종속변수 분포 + 연령대 박스플롯 */
ods graphics / imagename="fig1_outcome_dist" imagefmt=png reset=index width=7in height=4.5in;
title "Figure 1. Distribution of outcome and by age group";
proc sgplot data=work.total_prep;
  histogram &y_var / transparency=0.2;
  density &y_var;
run;

ods graphics / imagename="fig1b_box_by_age" imagefmt=png reset=index width=7in height=4.5in;
proc sgplot data=work.total_prep;
  vbox &y_var / category=age_grp;
run;

/* Fig 2: Model2 계수 포레스트 플롯 */
data work.forest;
  set work.parm_Model2;
  /* 숫자형 CI 추출을 위해 다시 계산 */
  length Parameter_c $200 Factor $80 Level $80 Term $100;
run;

proc sql;
  /* 원 데이터에서 숫자 CI 재계산 */
  create table work.forest as
  select Factor,
         coalesce(Level,'') as Level length=80,
         case
           when upcase(Factor)='AGE_GRP' and Level ne '' then cats('Age: ', Level, ' vs 2')
           when upcase(Factor)='SEX_CAT' and Level ne '' then cats('Sex: ', Level, ' vs Female')
           else Factor
         end as Term length=100,
         /* 이미 문자열로 저장된 EffStr 대신 다시 계산 */
         /* pe_Model2에서 Beta/SE 구해도 되지만 여기서는 parm_Model2 재활용 */
         .
  from work.parm_Model2
  ;
quit;

/* pe_Model2에서 수치정보 가져오기 */
proc sql;
  create table work.forest2 as
  select p.Factor,
         coalesce(p.Level,'') as Level length=80,
         case
           when upcase(p.Factor)='AGE_GRP' and p.Level ne '' then cats('Age: ', p.Level, ' vs 2')
           when upcase(p.Factor)='SEX_CAT' and p.Level ne '' then cats('Sex: ', p.Level, ' vs Female')
           else p.Factor
         end as Term length=100,
         e.Estimate as Beta,
         e.StdErr   as SE
  from work.parm_Model2 p
  left join work.pe_Model2 e
    on upcase(scan(e.Parameter,1,' '))=upcase(p.Factor)
   and strip(substr(e.Parameter, length(scan(e.Parameter,1,' '))+2)) = coalesce(p.Level,'')
  ;
quit;

data work.forest_final;
  set work.forest2;
  if missing(Beta) then delete;
  LCL = Beta - 1.96*SE;
  UCL = Beta + 1.96*SE;
run;

ods graphics / imagename="fig2_forest_model2" imagefmt=png reset=index width=7in height=5in;
title "Figure 2. Model 2 coefficients (beta with 95% CI)";
proc sgplot data=work.forest_final;
  highlow y=Term low=LCL high=UCL / type=line lineattrs=(thickness=2);
  scatter y=Term x=Beta / markerattrs=(symbol=diamondfilled size=8);
  refline 0 / axis=x lineattrs=(pattern=shortdash);
  xaxis label="Beta (95% CI)";
  yaxis discreteorder=data;
run;

/* Fig 3: 상관 히트맵 */
ods graphics / imagename="fig3_corr_heatmap" imagefmt=png reset=index width=6.5in height=6in;
title "Figure 3. Correlation heatmap";
proc sgplot data=work.corr_long;
  heatmap x=X y=Y colorresponse=R / colormodel=(blue white red) outline;
  text x=X y=Y text=R / textattrs=(size=8 weight=bold) transparency=0.2;
  xaxis display=(nolabel) fitpolicy=rotate;
  yaxis display=(nolabel);
run;

/* (옵션) Fig 4: 위경도 점지도 - 데이터에 Latitude, Longitude가 있을 때 */
%macro try_map;
  %if %sysfunc(varnum(%sysfunc(open(work.total_prep)), %sysfunc(varname(%sysfunc(open(work.total_prep)), %sysfunc(varnum(%sysfunc(open(work.total_prep)),Latitude)))))) %then %do;
    ods graphics / imagename="fig4_scatter_map" imagefmt=png reset=index width=7in height=5in;
    title "Figure 4. Locations (scatter)";
    proc sgplot data=work.total_prep;
      scatter x=Longitude y=Latitude / markerattrs=(size=5 color=steel) transparency=0.2;
    run;
  %end;
%mend;
%try_map;

title;
ods graphics off;

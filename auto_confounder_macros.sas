/* ================================================================
   Auto Confounder Helper Macros (Robust Versions)
   1) var_exist_filter
   2) drop_zero_variance_safe  (원본 개선)
   3) Wrapper: drop_zero_variance (옛 이름 호환)
   4) maybe_standardize (락 회피 + 재시도)
================================================================ */

/* 1. 변수 존재 필터 */
%macro var_exist_filter(list, out=filtered, ds=analysis);
  %local dsid keep i v;
  %let list=%sysfunc(compbl(&list));
  %if %length(%superq(list))=0 %then %do;
    %global &out; %let &out=;
    %put NOTE: var_exist_filter(&out): 입력 리스트 비어 있음;
    %return;
  %end;
  %if %sysfunc(exist(&ds))=0 %then %do;
    %put ERROR: var_exist_filter: 데이터셋 &ds 없음;
    %global &out; %let &out=;
    %return;
  %end;
  %let dsid=%sysfunc(open(&ds,i));
  %if &dsid=0 %then %do;
    %put ERROR: var_exist_filter: &ds open 실패 SYSMSG=%sysfunc(sysmsg());
    %global &out; %let &out=;
    %return;
  %end;
  %let keep=;
  %do i=1 %to %sysfunc(countw(&list,%str( )));
    %let v=%scan(&list,&i,%str( ));
    %if %sysfunc(varnum(&dsid,&v))>0 %then %let keep=&keep &v;
    %else %put WARNING: var_exist_filter: 변수 &v 미존재 → 제외;
  %end;
  %let rc=%sysfunc(close(&dsid));
  %let keep=%sysfunc(compbl(&keep));
  %global &out;
  %let &out=&keep;
  %put NOTE: var_exist_filter 결과 &out = <&&&out>;
%mend;

/* 2. Zero variance robust */
%macro drop_zero_variance_safe(
    list,
    out=filtered,
    ds=analysis,
    keep_level1=NO,
    trim_blank=YES
);
  %local cleaned n dsid num_list char_list i v vnum vtype rc final_keep;
  %let cleaned=%sysfunc(compbl(&list));
  %if %length(%superq(cleaned))=0 %then %do;
     %global &out; %let &out=;
     %put NOTE: drop_zero_variance_safe(&out): 빈 입력;
     %return;
  %end;
  %if %sysfunc(exist(&ds))=0 %then %do;
     %put ERROR: drop_zero_variance_safe: &ds 없음;
     %global &out; %let &out=;
     %return;
  %end;
  %let dsid=%sysfunc(open(&ds,i));
  %if &dsid=0 %then %do;
     %put ERROR: drop_zero_variance_safe: &ds open 실패 SYSMSG=%sysfunc(sysmsg());
     %global &out; %let &out=;
     %return;
  %end;

  %let num_list=;
  %let char_list=;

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

  /* 숫자형 표준편차 */
  %if %length(%superq(num_list)) %then %do;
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
  %else data _dzv_num_long; length var $32 std 8.; stop; run;

  /* 문자형 레벨 */
  %if %length(%superq(char_list)) %then %do;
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
      create table _dzv_char as select &sel_list from &ds;
    quit;
    data _dzv_char_long;
      set _dzv_char;
      array nlevs {*} _numeric_;
      do _i=1 to dim(nlevs);
        length var $32;
        var=scan(vname(nlevs[_i]),2,'_');
        nlevels=nlevs[_i];
        output;
      end;
      keep var nlevels;
    run;
  %end;
  %else data _dzv_char_long; length var $32 nlevels 8.; stop; run;

  %let final_keep=;
  %do i=1 %to &n;
    %let v=%scan(&cleaned,&i,%str( ));
    %local kept this_std this_nlev;
    %let kept=1;

    /* 숫자형 */
    %if %length(%superq(num_list)) and %sysfunc(indexw(&num_list,&v)) %then %do;
      %let this_std=.;
      proc sql noprint; select std into :this_std from _dzv_num_long where upcase(var)=upcase("&v"); quit;
      %if %sysevalf(%superq(this_std)=,boolean) %then %let this_std=0;
      %if %sysevalf(&this_std=0) %then %do;
         %put WARNING: dzv: 숫자형 &v 표준편차 0 → 제거;
         %let kept=0;
      %end;
    %end;
    /* 문자형 */
    %else %if %length(%superq(char_list)) and %sysfunc(indexw(&char_list,&v)) %then %do;
      %let this_nlev=0;
      proc sql noprint; select nlevels into :this_nlev from _dzv_char_long where upcase(var)=upcase("&v"); quit;
      %if %sysevalf(%superq(this_nlev)=,boolean) %then %let this_nlev=0;
      %if %sysevalf(&this_nlev<=1) %then %do;
         %if %upcase(&keep_level1)=YES %then
           %put NOTE: dzv: 문자형 &v 레벨 &this_nlev (≤1)이지만 keep_level1=YES → 유지;
         %else %do;
           %put WARNING: dzv: 문자형 &v 레벨 &this_nlev (≤1) → 제거;
           %let kept=0;
         %end;
      %end;
    %end;

    %if &kept %then %let final_keep=&final_keep &v;
  %end;

  %let final_keep=%sysfunc(compbl(&final_keep));
  %global &out;
  %let &out=&final_keep;
  %put NOTE: drop_zero_variance_safe 결과 &out=<&&&out>;
%mend;

/* 3. 호환 wrapper (기존 이름) */
%macro drop_zero_variance(list, out=filtered, ds=analysis);
  %drop_zero_variance_safe(&list, out=&out, ds=&ds);
%mend;

/* 4. 표준화 (간단 버전) */
%macro maybe_standardize(in=analysis_raw, out=analysis, exposures=, standardize=YES);
  %if %sysfunc(exist(&in))=0 %then %do;
     %put ERROR: maybe_standardize: &in 없음;
     %return;
  %end;
  %let exp_clean=;
  %let dsid=%sysfunc(open(&in,i));
  %if &dsid %then %do;
    %do i=1 %to %sysfunc(countw(&exposures,%str( )));
      %let v=%scan(&exposures,&i,%str( ));
      %if %sysfunc(varnum(&dsid,&v))>0 %then %let exp_clean=&exp_clean &v;
      %else %put WARNING: maybe_standardize: &v 미존재 → 제외;
    %end;
    %let rc=%sysfunc(close(&dsid));
  %end;
  %let exp_clean=%sysfunc(compbl(&exp_clean));
  %if %upcase(&standardize)=YES and %length(&exp_clean) %then %do;
     proc stdize data=&in out=&out method=std;
       var &exp_clean;
     run;
     %put NOTE: maybe_standardize: 표준화 변수 = &exp_clean;
  %end;
  %else %do;
     data &out; set &in; run;
     %put NOTE: maybe_standardize: 표준화 스킵 또는 유효 변수 없음;
  %end;
%mend;

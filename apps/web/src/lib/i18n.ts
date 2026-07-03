import { cookies } from "next/headers";

export type Locale = "en" | "zh";

const messages: Record<Locale, Record<string, string>> = {
  en: {
    appName: "AI Wrongbook",
    appSubName: "Teacher Demo",
    dashboard: "Dashboard",
    assignments: "Assignments",
    analytics: "Analytics",
    wrongbook: "Wrongbook",
    settings: "Settings",
    teacherName: "Demo Teacher",
    teacherRole: "Class 1 Math",
    teacherDashboard: "Teacher Dashboard",
    dashboardSubtitle: "Daily homework scanning, AI grading, common mistakes, personalized redo sheets.",
    runDemoWorkflow: "Run demo workflow",
    submittedScans: "Submitted scans",
    averageScore: "Average score",
    demoAssignments: "Demo assignments",
    newAssignment: "New assignment",
    title: "Title",
    className: "Class",
    questions: "Questions",
    submissions: "Submissions",
    actions: "Actions",
    open: "Open",
    template: "Template",
    language: "Language",
    english: "English",
    chinese: "中文",
    displayLanguage: "Display language",
    settingsSubtitle: "Choose the demo interface language.",
    assignmentDetail: "Assignment detail",
    classAnalytics: "Class analytics",
    topWrongQuestion: "Top wrong question",
    topKnowledgeGap: "Top knowledge gap",
    teacherReview: "Teacher review",
    reviewUncertain: "Review uncertain results",
    personalWrongbook: "Personal wrongbook",
    templateAnnotation: "Template annotation",
    recognizeAndGrade: "Recognize and grade",
    saveLanguage: "Save language"
  },
  zh: {
    appName: "AI 错题本",
    appSubName: "教师演示",
    dashboard: "仪表盘",
    assignments: "作业",
    analytics: "学情分析",
    wrongbook: "错题本",
    settings: "设置",
    teacherName: "演示教师",
    teacherRole: "一班数学",
    teacherDashboard: "教师工作台",
    dashboardSubtitle: "日常作业扫描、AI 批改、共性错题分析、个性化错题打印。",
    runDemoWorkflow: "运行演示流程",
    submittedScans: "已提交扫描",
    averageScore: "平均分",
    demoAssignments: "演示作业",
    newAssignment: "新建作业",
    title: "标题",
    className: "班级",
    questions: "题目",
    submissions: "提交",
    actions: "操作",
    open: "打开",
    template: "模板",
    language: "语言",
    english: "English",
    chinese: "中文",
    displayLanguage: "界面语言",
    settingsSubtitle: "选择演示系统的界面语言。",
    assignmentDetail: "作业详情",
    classAnalytics: "班级学情",
    topWrongQuestion: "高频错题",
    topKnowledgeGap: "薄弱知识点",
    teacherReview: "教师复核",
    reviewUncertain: "复核不确定结果",
    personalWrongbook: "个性错题本",
    templateAnnotation: "模板标注",
    recognizeAndGrade: "识别并批改",
    saveLanguage: "保存语言"
  }
};

export type Messages = Record<string, string>;

export async function getLocale(): Promise<Locale> {
  const store = await cookies();
  const value = store.get("aiwb_locale")?.value;
  return value === "zh" ? "zh" : "en";
}

export async function getMessages(): Promise<Messages> {
  return messages[await getLocale()];
}

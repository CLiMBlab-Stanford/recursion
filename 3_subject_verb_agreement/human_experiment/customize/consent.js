var consent = {
    type: jsPsychSurveyText,
    questions: [{
      prompt: `<div style="max-width: 700px; margin: auto; font-family: Arial, sans-serif; line-height: 1.6;">
  <h2>Information sheet and consent</h2>

  <p><strong>STUDY TITLE:</strong> Study of Language and Cognition</p>
  <p><strong>Protocol Director:</strong> Cory Shain</p>

  <p><strong>DESCRIPTION:</strong> We invite you to participate in a research study on 
language production and comprehension. In this experiment, you will be 
asked to do a task, such as read some text, write some text, view an image, 
listen to an audio file, or complete a questionnaire. You may be asked to 
turn on your webcam so that we can study how your eyes move over the 
screen. The task will help us learn more about how people think and use 
language. Please note that you can participate only if you are an <strong>adult native speaker of English.</strong></p>

  <p><strong>RISKS AND BENEFITS:</strong> There are minimal risks, costs, or discomforts in
this study and this judgment is based on a large body of experience with 
the same or similar procedures with people of similar ages, sex, origins, 
etc.  We cannot and do not guarantee or promise that you will receive any 
benefits from this study. Your participation will contribute to the common 
good by helping us better understand language and the mind.</p>

  <p><strong>TIME INVOLVEMENT:</strong> The questionnaire will take you less than two hours to complete. </p>

  <p><strong>PAYMENTS:</strong> You will be paid for your participation at the posted rate on 
the platform, consistent with online payment standards. There is no cost to
you for participating in this study.</p>

  <p><strong>PRIVACY AND CONFIDENTIALITY:</strong> Any eye-tracking happens 
entirely in your browser, not in the cloud. No images, video, audio, or 
other identifiable information is recorded or transmitted to us at any point
during this experiment. If your webcam is used in this experiment, it will 
be automatically switched off when your participation ends. The data from
this experiment will only be used for research on language and cognition. 
Study data, including eye-movement data and behavioral responses, will 
be stored securely, in compliance with Stanford University standards, 
minimizing the risk of confidentiality breach. Your individual privacy will 
be maintained during the research and in all published and written data 
resulting from the study.</p>

  <p><strong>SUBJECT'S RIGHTS:</strong> If you have read this form and have decided to participate in this project, please understand your participation is voluntary and you have the right to withdraw your consent or discontinue participation at any time without penalty or loss of benefits to which you are otherwise entitled. You have the right to refuse to answer particular questions. Your individual privacy will be maintained in all published and written data resulting from the study.</p>

  <p><strong>CONTACT INFORMATION:</strong> Questions, Concerns, or Complaints: If you
have any questions, concerns, or complaints about this research study, its 
procedures, risks, and benefits, please contact Dr. Cory Shain at 
theclimblab@stanford.edu or by phone at (650) 723-4284. Email is 
preferred.</p>

  <p><strong>Independent Contact:</strong> If you are not satisfied with how this study is being conducted, or if you have any concerns, complaints, or general questions about the research or your rights as a participant, please contact the Stanford Institutional Review Board (IRB) to speak to someone independent of the research team at (650) 723-2480 or toll free at 1-866-680-2906. You can also write to the Stanford IRB, Stanford University, Stanford, CA 94305-5401 or email <a href="mailto:irbonmed@stanford.edu">irbonmed@stanford.edu</a>.</p>

  <p><strong>WAIVER OF DOCUMENTATION:</strong><br>
  If you agree to participate in this research, please type <b>I acknowledge and agree to the terms of this consent form.</b> in the text box below and click the "Continue" button. If you do not agree to participate in this research, please close the browser window and exit the experiment.</p>
</div>
`,
      required: true,
      name: 'consent'
    }],
    button_label: 'Continue',
    on_load: function(){
        window.scrollTo(0,0)
      }
    };